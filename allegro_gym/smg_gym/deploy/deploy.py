# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import isaacgym

import numpy as np
import os
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import pandas as pd
# from ipdb import set_trace
from pynput import keyboard
from smg_gym.utils.ppo_adapt_utils.models.models import ActorCritic
from smg_gym.utils.ppo_adapt_utils.models.running_mean_std import RunningMeanStd
import torch
from smg_gym.utils.ppo_adapt_utils.misc import tprint

import rospy
from smg_gym.deploy.robots.allegro import Allegro
from smg_gym.deploy.robots.multi_digitac import MultiDigitac
from smg_gym.tasks.allegro_object_task_params import AllegroObjectTaskDimensions

def _joint_pos_allegro2sim(obses):
    obs_index = obses[0:4]
    obs_middle = obses[4:8]
    obs_ring = obses[8:12]
    obs_thumb = obses[12:16]
    obses = np.concatenate([obs_index, obs_thumb, obs_middle, obs_ring]).astype(np.float32)
    return obses

def _action_sim2allegro(actions):
    cmd_act = actions.copy()
    cmd_act[[4, 5, 6, 7]] = actions[[8, 9, 10, 11]]
    cmd_act[[12, 13, 14, 15]] = actions[[4, 5, 6, 7]]
    cmd_act[[8, 9, 10, 11]] = actions[[12, 13, 14, 15]]
    return cmd_act

def _tactile_allegro2sim(contacts, contact_pose, contact_force, contact_force_mags):

    contact_pose_pinky = [contact_pose[0][0], -contact_pose[0][1]] if contacts[0] else [0.0, 0.0]
    contact_pose_middle = [contact_pose[1][0], -contact_pose[1][1]] if contacts[1] else [0.0, 0.0]
    contact_pose_index = [contact_pose[2][0], -contact_pose[2][1]] if contacts[2] else [0.0, 0.0]
    contact_pose_thumb = [contact_pose[3][0], -contact_pose[3][1]] if contacts[3] else [0.0, 0.0]
    contact_pose = np.deg2rad([contact_pose_index, contact_pose_thumb, contact_pose_middle, contact_pose_pinky]).astype(np.float32)

    contact_force_pinky = [contact_force[0][1], -contact_force[0][2], contact_force[0][0]] if contacts[0] else [0.0, 0.0, 0.0]
    contact_force_middle = [contact_force[1][1], -contact_force[1][2], contact_force[1][0]] if contacts[1] else [0.0, 0.0, 0.0]
    contact_force_index = [contact_force[2][1], -contact_force[2][2], contact_force[2][0]] if contacts[2] else [0.0, 0.0, 0.0]
    contact_force_thumb = [contact_force[3][1], -contact_force[3][2], contact_force[3][0]] if contacts[3] else [0.0, 0.0, 0.0]
    contact_force = np.array([contact_force_index, contact_force_thumb, contact_force_middle, contact_force_pinky]).astype(np.float32)
    
    contact_force_mags_pinky = contact_force_mags[0] if contacts[0] else 0.0
    contact_force_mags_middle = contact_force_mags[1] if contacts[1] else 0.0
    contact_force_mags_index = contact_force_mags[2] if contacts[2] else 0.0
    contact_force_mags_thumb = contact_force_mags[3] if contacts[3] else 0.0
    contact_force_mags = np.array([contact_force_mags_index, contact_force_mags_thumb, contact_force_mags_middle, contact_force_mags_pinky]).astype(np.float32)
    
    contact_pinky = contacts[0]
    contact_middle = contacts[1]
    contact_index = contacts[2]
    contact_thumb = contacts[3]
    contacts = np.array([contact_index, contact_thumb, contact_middle, contact_pinky]).astype(np.int8)

    return contacts, contact_pose, contact_force, contact_force_mags

def _fingertip_allegro2sim(fingertip_pos, fingertip_orn):

    tcp_pos_index = fingertip_pos[0:3]
    tcp_pos_middle = fingertip_pos[3:6]
    tcp_pos_ring = fingertip_pos[6:9]
    tcp_pos_thumb = fingertip_pos[9:12]
    fingertip_pos = np.concatenate([[tcp_pos_index], [tcp_pos_thumb], [tcp_pos_middle], [tcp_pos_ring]]).astype(np.float32)
    
    tcp_orn_index = fingertip_orn[0:4]
    tcp_orn_middle = fingertip_orn[4:8]
    tcp_orn_ring = fingertip_orn[8:12]
    tcp_orn_thumb = fingertip_orn[12:16]
    fingertip_orn = np.concatenate([[tcp_orn_index], [tcp_orn_thumb], [tcp_orn_middle], [tcp_orn_ring]]).astype(np.float32)

    return fingertip_pos, fingertip_orn

def canonicalise_quat(quat, eps=1e-9):
    canon_quat = quat / quat.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)
    canon_quat[torch.where(canon_quat[..., 3] < 0)] *= -1
    return canon_quat

def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)

class HardwarePlayer(object):
    def __init__(self, model_path, axis):
        angle = 1.0
        self.action_scale = np.deg2rad(angle)
        self.action_ema = 0.75
        self.max_position_delta_rad = np.deg2rad(angle)
        self.actions_num = 16
        self.control_freq = 20
        self.max_steps = 600
        self._dims = AllegroObjectTaskDimensions
        self.device = 'cuda'

        # Task variable
        self.pivot_axel_workframe = torch.tensor(axis, dtype=torch.float, device=self.device)

        # Get config observation info
        config = OmegaConf.load(
            os.path.join(Path(model_path).parent.parent, 'config.yaml')
        )
        self.obs_buf_cfg = config.task.enabled_obs
        self.priv_obs_buf_cfg = config.task.enabled_priv_obs
        self.proprio_hist_length = config.task.enabled_history_obs.history_obs_len
        self.proprio_hist_buf_cfg = config.task.enabled_history_obs

        self.obs_shape = (self.calculate_buffer_size(self.obs_buf_cfg),)
        self.priv_obs_size = self.calculate_buffer_size(self.priv_obs_buf_cfg)
        self.proprio_hist_shape = (self.proprio_hist_length , self.calculate_buffer_size(self.proprio_hist_buf_cfg))

        net_config = {
            'actor_units': [512, 256, 128],
            'priv_mlp_units': [256, 128, 8],
            'actions_num': self.actions_num,
            'obs_input_shape': self.obs_shape,
            'priv_info': True,
            'proprio_adapt': True,
            'priv_info_dim': self.priv_obs_size,
            'priv_info_embed_dim': 8,
            'proprio_hist_dim': self.proprio_hist_shape,
            'trainable_modules': 'prioprio_adapt',
        }

        self.model = ActorCritic(net_config)
        self.model.to(self.device)
        self.model.eval()
        self.running_mean_std = RunningMeanStd(self.obs_shape).to(self.device)
        self.running_mean_std.eval()
        self.sa_mean_std = RunningMeanStd(self.proprio_hist_shape).to(self.device)
        self.sa_mean_std.eval()
        # self.restore(model_path)
        
        # hand setting
        # Fingers a bit lower and bent
        # self.init_pose = np.array([
        #     -0.0048,  1.1886,  0.5068, 0.2981,  1.2478,  0.9452,  0.3797, 0.2190,
        #     -0.0337,  0.9848,  0.3619,  0.2413, 0.0048,  1.2997,  0.3909,  0.3454
        # ])
        # Fingers a bit higher and straighter
        self.init_pose = np.array([
            0.0482,  1.1886,  0.5068, 0.2981,  1.2420,  0.9452,  0.3797, 0.2190,
            -0.0530,  0.9571,  0.3619,  0.2413, -0.0964,  1.2997,  0.3909,  0.3454
        ])
        self.allegro_dof_lower = torch.from_numpy(np.array([
            -0.4700, -0.1960, -0.1740, -0.2270, 0.2630, -0.1050, -0.1890, -0.1620,
            -0.4700, -0.1960, -0.1740, -0.2270, -0.4700, -0.1960, -0.1740, -0.2270
        ])).to(self.device)
        self.allegro_dof_upper = torch.from_numpy(np.array([
            0.4700, 1.6100, 1.7090, 1.6180, 1.3960, 1.1630, 1.6440, 1.7190,
            0.4700, 1.6100, 1.7090, 1.6180, 0.4700, 1.6100, 1.7090, 1.6180
        ])).to(self.device)

        # try to set up rospy
        rospy.init_node('example')
        self.allegro = Allegro(hand_topic_prefix='allegroHand_0')
        # Wait for connections.
        rospy.sleep(0.5)

        # Set up mult digitc sensors
        sensor_source_ids = [0, 2, 4, 6]
        sensor_names = ['tip_4', 'tip_3', 'tip_6', 'tip_1']
        self.digitac = MultiDigitac(sensor_source_ids, sensor_names, display_sensor=True)
        self.digitac.start()

        while not self.digitac.is_dectecting():
            rospy.sleep(0.5)
            print("Waiting for digitac detection")

        print("Detection started, program starting")

        # Set up the keyboard listener in a separate thread
        self.keyboard_listener = keyboard.Listener(on_release=self.stop_loop)
        self.exit_flag = False
        self.begin_rotate_flag = False
        self.hardware_open = True

        # For recoding data 
        self.df = pd.DataFrame(
            columns=['actions', 'joint_pos','fingertip_pos', 'fingertip_orn', 
                     'bool_tip_contacts', "net_tip_contact_forces", "net_tip_contact_force_mags", "tip_contact_pose"]
        )
        data_dir = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
        sample_name = 'rollout_for_paper'
        self.csv_filename = os.path.join(
            data_dir,
            'trajectories',
            sample_name,
            'allegro_rollout.csv'
        )
        os.makedirs(Path(self.csv_filename).parent, exist_ok=True)
        
        self.setup_observation()

    def setup_observation(self):
        self.fingertip_pos = torch.zeros((1, self._dims.FingertipPosDim.value), dtype=torch.float, device=self.device)
        self.fingertip_orn = torch.zeros((1, self._dims.FingertipOrnDim.value), dtype=torch.float, device=self.device)
        self.prev_action = torch.zeros((1, self._dims.ActionDim.value), dtype=torch.float, device=self.device)
        self.target_joint_pos = torch.zeros((1, self._dims.JointPositionDim.value), dtype=torch.float, device=self.device)
        self.tip_object_contacts = torch.zeros((1, self._dims.NumFingers.value), dtype=torch.float, device=self.device)
        self.net_tip_contact_forces = torch.zeros((1, self._dims.FingerContactForceDim.value), dtype=torch.float, device=self.device)
        self.contact_force_mags = torch.zeros((1, self._dims.NumFingers.value), dtype=torch.float, device=self.device)
        self.tip_contact_pose = torch.zeros((1, self._dims.FingerContactPoseDim.value), dtype=torch.float, device=self.device)

    def compute_observation(self):
        
        # Poll observations 
        joint_pos, _ = self.allegro.poll_joint_position(wait=True) # closer to control rate if wait=False
        _, tip_object_contacts = self.digitac.get_contacts()
        tip_contact_pose, _, net_tip_contact_forces, contact_force_mags = self.digitac.get_tactile()

        # Compute joint observations
        joint_pos = _joint_pos_allegro2sim(joint_pos)
        self.joint_pos = torch.from_numpy(joint_pos.astype(np.float32)).cuda()
        
        # Compute fingertip observations
        fingertip_pos, fingertip_orn = self.allegro.poll_fingertip_pose()
        fingertip_pos, fingertip_orn = _fingertip_allegro2sim(fingertip_pos, fingertip_orn)
        self.fingertip_pos = torch.from_numpy(fingertip_pos.astype(np.float32)).cuda().reshape(self._dims.FingertipPosDim.value)
        self.fingertip_orn = canonicalise_quat(torch.from_numpy(fingertip_orn.astype(np.float32)).cuda()).reshape(self._dims.FingertipOrnDim.value)

        # Compute tactile observations
        (tip_object_contacts, 
         tip_contact_pose, 
         net_tip_contact_forces,
         contact_force_mags) = _tactile_allegro2sim(tip_object_contacts, tip_contact_pose, net_tip_contact_forces, contact_force_mags)
        self.tip_object_contacts = torch.from_numpy(tip_object_contacts).cuda()
        self.tip_contact_pose = torch.from_numpy(tip_contact_pose).cuda().reshape(self._dims.FingerContactPoseDim.value)
        self.net_tip_contact_forces = torch.from_numpy(net_tip_contact_forces).cuda().reshape(self._dims.FingerContactForceDim.value)
        self.contact_force_mags = torch.from_numpy(contact_force_mags).cuda()


    def calculate_buffer_size(self, buf_cfg):
        """
        Calculate size of the buffer for observations and states.
        """
 
        buf_size = 0

        if "joint_pos" in buf_cfg.keys() and buf_cfg["joint_pos"]:
            buf_size += self._dims.JointPositionDim.value
        if "joint_vel" in buf_cfg.keys() and buf_cfg["joint_vel"]:
            buf_size += self._dims.JointVelocityDim.value
        if "joint_eff" in buf_cfg.keys() and buf_cfg["joint_eff"]:
            buf_size += self._dims.JointTorqueDim.value
        if "fingertip_pos" in buf_cfg.keys() and buf_cfg["fingertip_pos"]:
            buf_size += self._dims.FingertipPosDim.value
        if "fingertip_orn" in buf_cfg.keys() and buf_cfg["fingertip_orn"]:
            buf_size += self._dims.FingertipOrnDim.value
        if "latest_action" in buf_cfg.keys() and buf_cfg["latest_action"]:
            buf_size += self._dims.ActionDim.value
        if "prev_action" in buf_cfg.keys() and buf_cfg["prev_action"]:
            buf_size += self._dims.ActionDim.value
        if "target_joint_pos" in buf_cfg.keys() and buf_cfg["target_joint_pos"]:
            buf_size += self._dims.JointPositionDim.value
        if "hand_orn" in buf_cfg.keys() and buf_cfg["hand_orn"]:
            buf_size += self._dims.OrnDim.value
        if "bool_tip_contacts" in buf_cfg.keys() and buf_cfg["bool_tip_contacts"]:
            buf_size += self._dims.NumFingers.value
        if "net_tip_contact_forces" in buf_cfg.keys() and buf_cfg["net_tip_contact_forces"]:
            buf_size += self._dims.FingerContactForceDim.value
        if "net_tip_contact_force_mags" in buf_cfg.keys() and buf_cfg["net_tip_contact_force_mags"]:
            buf_size += self._dims.NumFingers.value
        if "ft_sensor_contact_forces" in buf_cfg.keys() and buf_cfg["ft_sensor_contact_forces"]:
            buf_size += self._dims.FingerContactForceDim.value
        if "ft_sensor_contact_torques" in buf_cfg.keys() and buf_cfg["ft_sensor_contact_torques"]:
            buf_size += self._dims.FingerContactTorqueDim.value
        if "tip_contact_positions" in buf_cfg.keys() and buf_cfg["tip_contact_positions"]:
            buf_size += self._dims.FingertipPosDim.value
        if "tip_contact_normals" in buf_cfg.keys() and buf_cfg["tip_contact_normals"]:
            buf_size += self._dims.FingerContactForceDim.value
        if "tip_contact_force_mags" in buf_cfg.keys() and buf_cfg["tip_contact_force_mags"]:
            buf_size += self._dims.NumFingers.value
        if "tip_contact_pose" in buf_cfg.keys() and buf_cfg["tip_contact_pose"]:
            buf_size += self._dims.FingerContactPoseDim.value
        if "object_pos" in buf_cfg.keys() and buf_cfg["object_pos"]:
            buf_size += self._dims.PosDim.value
        if "object_orn" in buf_cfg.keys() and buf_cfg["object_orn"]:
            buf_size += self._dims.OrnDim.value
        if "object_kps" in buf_cfg.keys() and buf_cfg["object_kps"]:
            buf_size += self._dims.KeypointPosDim.value
        if "object_linvel" in buf_cfg.keys() and buf_cfg["object_linvel"]:
            buf_size += self._dims.LinearVelocityDim.value
        if "object_angvel" in buf_cfg.keys() and buf_cfg["object_angvel"]:
            buf_size += self._dims.AngularVelocityDim.value
        if "object_forces" in buf_cfg.keys() and buf_cfg["object_forces"]:
            buf_size += self._dims.ForceDim.value
        if "object_masses" in buf_cfg.keys() and buf_cfg["object_masses"]:
            buf_size += self._dims.MassDim.value
        if "object_dims" in buf_cfg.keys() and buf_cfg["object_dims"]:
            buf_size += self._dims.ObjDimDim.value
        if "object_scales" in buf_cfg.keys() and buf_cfg["object_scales"]:
            buf_size += self._dims.ObjScaleDim.value
        if "object_com" in buf_cfg.keys() and buf_cfg["object_com"]:
            buf_size += self._dims.PosDim.value
        if "goal_pos" in buf_cfg.keys() and buf_cfg["goal_pos"]:
            buf_size += self._dims.PosDim.value
        if "goal_orn" in buf_cfg.keys() and buf_cfg["goal_orn"]:
            buf_size += self._dims.OrnDim.value
        if "goal_kps" in buf_cfg.keys() and buf_cfg["goal_kps"]:
            buf_size += self._dims.KeypointPosDim.value
        if "active_quat" in buf_cfg.keys() and buf_cfg["active_quat"]:
            buf_size += self._dims.OrnDim.value
        if "pivot_axel_vec" in buf_cfg.keys() and buf_cfg["pivot_axel_vec"]:
            buf_size += self._dims.VecDim.value
        if "pivot_axel_pos" in buf_cfg.keys() and buf_cfg["pivot_axel_pos"]:
            buf_size += self._dims.PosDim.value
        if "desired_sym_pivot_axel" in buf_cfg.keys() and buf_cfg["desired_sym_pivot_axel"]:
            buf_size += self._dims.VecDim.value + 1

        return buf_size
    
    def fill_observation_buffers(self, buf, buf_cfg):
        start_offset, end_offset = 0, 0
        # joint position
        if buf_cfg["joint_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointPositionDim.value
            buf[start_offset:end_offset] = self.joint_pos
        # fingertip positions
        if buf_cfg["fingertip_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingertipPosDim.value
            buf[start_offset:end_offset] = self.fingertip_pos
        # fingertip orn
        if buf_cfg["fingertip_orn"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingertipOrnDim.value
            buf[start_offset:end_offset] = self.fingertip_orn
        # previous actions
        if buf_cfg["prev_action"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ActionDim.value
            buf[start_offset:end_offset] = self.prev_action
        # target joint position
        if buf_cfg["target_joint_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointPositionDim.value
            buf[start_offset:end_offset] = self.target_joint_pos
        # boolean tips in contacts
        if buf_cfg["bool_tip_contacts"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.NumFingers.value
            buf[start_offset:end_offset] = self.tip_object_contacts
        # tip contact forces
        if buf_cfg["net_tip_contact_forces"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactForceDim.value
            buf[start_offset:end_offset] = self.net_tip_contact_forces
        # tip contact force magnitudes 
        if buf_cfg["net_tip_contact_force_mags"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.NumFingers.value
            buf[start_offset:end_offset] = self.contact_force_mags
        # tip contact pose 
        if buf_cfg["tip_contact_pose"]:
            start_offset = end_offset
            end_offset = start_offset + 8
            buf[start_offset:end_offset] = self.tip_contact_pose
        # target pivot axel vec
        if buf_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            buf[start_offset:end_offset] = self.pivot_axel_workframe

    def add_to_csv(self, joint_pos, fingertip_pos, fingertip_orn, 
                   tip_object_contacts, net_tip_contact_forces, contact_force_mags, tip_contact_pose,
                   actions, row_counter):
        
        self.df.loc[row_counter] = [
            list(actions.squeeze().cpu().numpy()),
            list(joint_pos.cpu().numpy()),              # joint pos (16)
            list(fingertip_pos.cpu().numpy()),          # fingertip pos (12)
            list(fingertip_orn.cpu().numpy()),          # fingertip orn (16)
            list(tip_object_contacts.cpu().numpy()),    # bool contact (4)
            list(net_tip_contact_forces.cpu().numpy()), # net tip contact force {12}
            list(contact_force_mags.cpu().numpy()),     # net tip contact force mags (4)
            list(np.rad2deg(tip_contact_pose.cpu().numpy())),       # tip contact pose (8)
        ]

    def __exit__(self, exc_type, exc_value, traceback):
        print('Exiting program and shutting down...')
        self.close()

    def __del__(self):
        print('Allegro deleting, shutting down...')
        self.close()
    
    def close(self):
        if self.hardware_open:
            self.keyboard_listener.stop()
            self.allegro.disconnect()
            self.digitac.close()
            self.hardware_open = False
            print('Allegro closed and thread joined.')

    # Function to stop the loop
    def stop_loop(self, key):
        if key == keyboard.Key.esc:
            print("Exiting the loop...")
            self.exit_flag = True
            self.done = True

    def init_hand(self):

        self.ros_rate = rospy.Rate(self.control_freq)

        print('Intiializing initial joint position')

        # command to the initial position
        for t in range(self.control_freq * 4):
            tprint(f'setup {t} / {self.control_freq * 4}')
            init_command = _action_sim2allegro(self.init_pose)
            self.allegro.command_joint_position(init_command)
            obses, _ = self.allegro.poll_joint_position(wait=True)
            self.ros_rate.sleep()

        print('Ready to rotate....')
        user_input = input("Do you wish to continue? ")
        
        if user_input in ['y', 'Yes', 'Y', 'yes']:
            self.begin_rotate_flag = True
            return True
        else:
            return False
        
    def set_pivot_axis(self, axis):
        self.pivot_axel_workframe = torch.tensor(axis, dtype=torch.float, device=self.device)
        print('Setting pivot axis to ', axis)
        
    def run_rotate(self, control_mode):

        # hardware deployment buffer
        obs_buf = torch.from_numpy(np.zeros((1, *self.obs_shape)).astype(np.float32)).cuda()
        cur_obs_buf = torch.from_numpy(np.zeros(self.obs_shape).astype(np.float32)).cuda()
        proprio_hist_buf = torch.from_numpy(np.zeros((1, *self.proprio_hist_shape)).astype(np.float32)).cuda()
        cur_proprio_buf = torch.from_numpy(np.zeros(self.proprio_hist_shape[1]).astype(np.float32)).cuda()
        
        self.compute_observation()
        self.target_joint_pos = self.joint_pos[None].clone()
        self.prev_action = torch.from_numpy(np.zeros(self.actions_num).astype(np.float32)).cuda()
        # cur_obs_buf = unscale(obses, self.allegro_dof_lower, self.allegro_dof_upper)[None]

        # Fill observation buffers
        self.fill_observation_buffers(cur_obs_buf, self.obs_buf_cfg)
        self.fill_observation_buffers(cur_proprio_buf, self.proprio_hist_buf_cfg)
        obs_buf[:, :] = cur_obs_buf.clone()
        proprio_hist_buf[:, :] = cur_proprio_buf.clone()

        # For recording data
        counter = 0

        # Add initial action
        initial_action = torch.zeros(16)
        self.add_to_csv(self.joint_pos, self.fingertip_pos, self.fingertip_orn, 
                        self.tip_object_contacts, self.net_tip_contact_forces, self.contact_force_mags, self.tip_contact_pose,
                        initial_action, counter)
        counter += 1

        # Start the keyboard listener thread
        self.keyboard_listener.start()

        while (not self.exit_flag):
            obs = self.running_mean_std(obs_buf.clone())
            input_dict = {
                'obs': obs,
                'proprio_hist': self.sa_mean_std(proprio_hist_buf.clone()),
            }
            if control_mode == 'static':
                action = torch.zeros(self.actions_num, dtype=torch.float, device=self.device)
            elif control_mode == 'nn_policy':
                action, _ = self.model.act_inference(input_dict)
            else:
                raise ValueError(f'Control mode {control_mode} is not recognised.')
            action = torch.clamp(action, -1.0, 1.0)
            # print(action)
            scaled_actions = action.clone().to(self.device) * self.action_scale
            action_buf = self.action_ema * scaled_actions + (1-self.action_ema) * self.prev_action
            self.prev_action = action_buf.clone()

            action_buf = torch.clamp(action_buf, -self.max_position_delta_rad, self.max_position_delta_rad)

            target = self.target_joint_pos + action_buf
            target = torch.clip(target, self.allegro_dof_lower, self.allegro_dof_upper)
            self.target_joint_pos = target.clone()
            # interact with the hardware
            commands = target.cpu().numpy()[0]
            commands = _action_sim2allegro(commands)
            self.allegro.command_joint_position(commands)
            self.ros_rate.sleep()  # keep 20 Hz command
            # get o_{t+1}
            
            self.compute_observation()
            self.fill_observation_buffers(cur_obs_buf, self.obs_buf_cfg)
            self.fill_observation_buffers(cur_proprio_buf, self.proprio_hist_buf_cfg)

            obs_buf[:, :] = cur_obs_buf.clone()
            priv_proprio_buf = proprio_hist_buf[:, 1:30, :].clone()
            proprio_hist_buf[:] = torch.cat([priv_proprio_buf,  cur_proprio_buf[None, None, ...]], dim=1)

            # Collect trajectory data
            self.add_to_csv(self.joint_pos, self.fingertip_pos, self.fingertip_orn, 
                            self.tip_object_contacts, self.net_tip_contact_forces, self.contact_force_mags, self.tip_contact_pose,
                            action, counter)
            counter += 1
            
            # print('Joint posiiton: ', self.joint_pos)
            # print('bool contact: ', self.tip_object_contacts)
            # print('TCP Pos: ', self.fingertip_pos)
            # print('TCP Orn: ',self.fingertip_orn)
            # print('Force mags: ', self.contact_force_mags)
            # print('Contact pose: ', torch.rad2deg(self.tip_contact_pose))
            # print(self.net_tip_contact_forces)

            if counter - 1 > self.max_steps:
                print('Max steps reached...')
                self.exit_flag = True

        # Save tactile images
        # img_path = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis/data'
        # self.digitac.save_tactile_img(img_path)
                
        # save data
        # if not self.exit_flag:
        #     print(f'Saving Data to {self.csv_filename}')
        #     self.df.to_csv(self.csv_filename, index=False)

        user_input = input("Episode finished, do you want to end? Press enter to end")

        # Close the connection
        print('Finished rotating and disconnecting....')
        self.close()

    def deploy(self, control_mode):

        # Initialize hand to starting configuration
        continue_flag = self.init_hand()
        if not continue_flag:
            self.close()
            return None
        
        # run in hand rotation 
        self.run_rotate(control_mode)
        
    def restore(self, fn):
        checkpoint = torch.load(fn)
        self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
        self.model.load_state_dict(checkpoint['model'])
        self.sa_mean_std.load_state_dict(checkpoint['sa_mean_std'])

if __name__ == '__main__':
    
    # used for first submission
    # directory = 'real_experiment'
    # model_type = 'proprio'
    # model_type = 'binary_contact'
    # model_type = 'binary_contact_1'
    # model_type = 'full_tactile'
    # model_type = 'full_tactile_1'
    # model_type = 'full_tactile_2'

    # observation_type = 'binary_contact'

    # -------------------- rebuttal ----------------------
    directory = 'real_experiment_1'
    
    # model_type = 'real_proprio_wo_gravity'
    # observation_type = 'proprio'
    
    # model_type = 'real_proprio'
    # observation_type = 'proprio'

    # model_type = 'real_proprio'
    # model_type = 'real_binary_touch'
    # observation_type = 'binary_touch'

    # model_type = 'real_proprio'
    # model_type = 'real_binary_touch'
    model_type = 'real_full_touch'
    observation_type = 'full_touch'

    # directory = 'tune_real_5'
    # model_type = 'binary_touch_sim_param_rollout'
    # observation_type = 'full_touch'

    model_path = f'/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/runs/rand_axis/{directory}/{model_type}/{observation_type}/prioprio_adapt_policy_stage2_nn/best.pth'

    # axis = [0.0, 0.0, 1.0]
    axis = [0.0, -1.0, 0.0]
    # axis = [1.0, 0.0, 0.0]
    # axis = [0.5, -0.5, 0.7071] # 45 degrees away to thumb

    # control_mode = 'static'
    control_mode = 'nn_policy'
    
    agent = HardwarePlayer(model_path, axis)
    agent.restore(model_path)
    agent.deploy(control_mode)