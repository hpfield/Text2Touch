# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
import isaacgym

import numpy as np
import os
import pandas as pd
# from ipdb import set_trace
from pynput import keyboard
from ast import literal_eval
import torch
import rospy

from smg_gym.utils.ppo_adapt_utils.misc import tprint
from smg_gym.deploy.robots.allegro import Allegro
from smg_gym.tasks.allegro_object_task_params import AllegroObjectTaskDimensions
from smg_gym.ppo_adapt_helpers.gaiting_param import init_joint_pos

def _joint_allegro2sim(joint_pos):
    joint_pos_index = joint_pos[0:4]
    joint_pos_middle = joint_pos[4:8]
    joint_pos_ring = joint_pos[8:12]
    joint_pos_thumb = joint_pos[12:16]
    joint_pos = np.concatenate([joint_pos_index, joint_pos_thumb, joint_pos_middle, joint_pos_ring]).astype(np.float32)
    return joint_pos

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

def _action_hora2allegro(actions):
    cmd_act = actions.copy()
    cmd_act[[4, 5, 6, 7]] = actions[[8, 9, 10, 11]]
    cmd_act[[12, 13, 14, 15]] = actions[[4, 5, 6, 7]]
    cmd_act[[8, 9, 10, 11]] = actions[[12, 13, 14, 15]]
    return cmd_act

def canonicalise_quat(quat, eps=1e-9):
    canon_quat = quat / quat.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)
    canon_quat[torch.where(canon_quat[..., 3] < 0)] *= -1
    return canon_quat

class HardwarePlayer(object):
    def __init__(self, control_mode, sample_name):
        angle = 1.0
        self.action_scale = np.deg2rad(angle)
        self.action_ema = 0.75
        self.max_position_delta_rad = np.deg2rad(angle)
        self.actions_num = 16
        self._dims = AllegroObjectTaskDimensions
        self.device = 'cuda'
        self.control_mode = control_mode
        self.max_steps = 100

        # hand setting
        # Initial grasp from simulation
        self.init_pose = np.array(init_joint_pos)
        self.allegro_dof_lower = torch.from_numpy(np.array([
            -0.4700, -0.1960, -0.1740, -0.2270, 0.2630, -0.1050, -0.1890, -0.1620,
            -0.4700, -0.1960, -0.1740, -0.2270, -0.4700, -0.1960, -0.1740, -0.2270
        ])).to(self.device)
        self.allegro_dof_upper = torch.from_numpy(np.array([
            0.4700, 1.6100, 1.7090, 1.6180, 1.3960, 1.1630, 1.6440, 1.7190,
            0.4700, 1.6100, 1.7090, 1.6180, 0.4700, 1.6100, 1.7090, 1.6180
        ])).to(self.device)

        # Action sampling
        if self.control_mode == 'sample_action':
            self.sample_action =  torch.from_numpy(np.array([
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0,
            ])).to(self.device)

        data_dir = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
        joint_dir = 'joint_trajectories'
        # Saved actions
        if self.control_mode in ['use_csv_joints', 'use_csv_action']:
            ref_df_name = os.path.join(
                data_dir,
                joint_dir,
                sample_name,
                'sampled_action.csv'
            )
            self.ref_df = pd.read_csv(ref_df_name)
            self.ref_df['actions'] = self.ref_df['actions'].apply(lambda x: literal_eval(x))
            self.ref_df['joint_pos'] = self.ref_df['joint_pos'].apply(lambda x: literal_eval(x))
            self.max_steps = len(self.ref_df) - 1

        # Define save csv filename
        self.csv_filename = os.path.join(
            data_dir,
            joint_dir,
            sample_name,
            f'allegro_{self.control_mode}_test.csv'
        )

        # try to set up rospy
        rospy.init_node('example')
        self.allegro = Allegro(hand_topic_prefix='allegroHand_0')
        # Wait for connections.
        rospy.sleep(0.5)

        # Set up the keyboard listener in a separate thread
        self.exit_flag = False
        self.keyboard_listener = keyboard.Listener(on_release=self.stop_loop)

    def __exit__(self, exc_type, exc_value, traceback):
        print('Exiting program and shutting down...')
        self.close()

    def __del__(self):
        print('Allegro deleting, shutting down...')
        self.close()
    
    def close(self):
        self.keyboard_listener.stop()
        self.allegro.disconnect()

    # Function to stop the loop
    def stop_loop(self, key):
        if key == keyboard.Key.esc:
            print("Exiting the loop...")
            self.exit_flag = True

    def get_action_csv(self, row_counter):
        if self.control_mode == 'use_csv_joints':
            action = torch.tensor(self.ref_df.loc[row_counter]['joint_pos'], dtype=torch.float, device=self.device).unsqueeze(0)
        elif self.control_mode == 'use_csv_action':
            action = torch.tensor(self.ref_df.loc[row_counter]['actions'], dtype=torch.float, device=self.device).unsqueeze(0)
        return action
    
    def add_to_csv(self, joint_pos, fingertip_pos, fingertip_orn, actions, 
                   latest_action, prev_action, target_joint_pos, row_counter):
        
        self.df.loc[row_counter] = [
            list(actions.squeeze().cpu().numpy()),
            list(joint_pos.cpu().numpy()),                          # joint pos (16)
            list(fingertip_pos.cpu().numpy()),                      # fingertip pos (12)
            list(fingertip_orn.cpu().numpy()),                      # fingertip orn (16)
            list(latest_action.squeeze().cpu().numpy()),            # latest action (16)
            list(prev_action.squeeze().cpu().numpy()),              # prev action (16)
            list(target_joint_pos.squeeze().cpu().numpy())          # target joint pos (16)
        ]

    def deploy(self):

        hz = 20
        ros_rate = rospy.Rate(hz)

        print('Intiializing initial joint position')

        # command to the initial position
        for t in range(hz * 4):
            tprint(f'setup {t} / {hz * 4}')
            init_command = _action_hora2allegro(self.init_pose)
            self.allegro.command_joint_position(init_command)
            joint_pos, _ = self.allegro.poll_joint_position(wait=True)
            ros_rate.sleep()

        print('Ready to colllect joint trajectory....')
        user_input = input("Do you wish to continue? ")
        
        if user_input in ['y', 'Yes', 'Y', 'yes']:
            pass
        else:
            return None

        joint_pos, _ = self.allegro.poll_joint_position(wait=True)
        joint_pos = _joint_allegro2sim(joint_pos)

        joint_pos = torch.from_numpy(joint_pos.astype(np.float32)).cuda()
        prev_target = joint_pos[None].clone()
        prev_action_buf = torch.zeros(self.actions_num, device=self.device, dtype=torch.float)

        fingertip_pos, fingertip_orn = self.allegro.poll_fingertip_pose()
        fingertip_pos, fingertip_orn = _fingertip_allegro2sim(fingertip_pos, fingertip_orn)
        fingertip_pos = torch.from_numpy(fingertip_pos.astype(np.float32)).cuda().reshape(self._dims.FingertipPosDim.value)
        fingertip_orn = canonicalise_quat(torch.from_numpy(fingertip_orn.astype(np.float32)).cuda()).reshape(self._dims.FingertipOrnDim.value)

        # Start the keyboard listener thread
        self.keyboard_listener.start()

        self.df = pd.DataFrame(
            columns=['actions', 'joint_pos','fingertip_pos', 'fingertip_orn', 
                     'latest_action', 'prev_action', 'target_joint_pos']
        )

        done = False
        counter = 0

        # Add initial action
        action = torch.zeros(self.actions_num, device=self.device, dtype=torch.float)
        self.add_to_csv(joint_pos, fingertip_pos, fingertip_orn, action, 
                        prev_action_buf, prev_action_buf, prev_target, counter)
        counter += 1
        
        rospy.sleep(1.0)

        t_prev = rospy.Time.now().to_sec()

        while ((not self.exit_flag) and (not done)):

            step = counter - 1

            if self.control_mode in ['sample_action',  'cosine', 'use_csv_action']:

                # Get action from csv or sample action
                if self.control_mode == 'sample_action':
                    action = self.sample_action.clone()
                    action = torch.clamp(action, -1.0, 1.0)
                    # print(action)
                
                # Get action from a cosine curve
                elif self.control_mode == 'cosine':
                    period = 25
                    omega = 2*torch.pi/period
                    action = torch.cos(torch.ones([1, self.actions_num], dtype=torch.float32, device=agent.device) * omega * step) 
                
                elif self.control_mode == 'use_csv_action':
                    action = self.get_action_csv(counter)

                # Scale actions and calculate target joint position
                scaled_actions = action.clone().to(self.device) * self.action_scale
                action_buf = self.action_ema * scaled_actions + (1-self.action_ema) * prev_action_buf
                prev_action_buf = action_buf.clone()
                action_buf = torch.clamp(action_buf,-self.max_position_delta_rad, self.max_position_delta_rad)

                target = prev_target + action_buf
                target = torch.clip(target, self.allegro_dof_lower, self.allegro_dof_upper)
                prev_target = target.clone()

                # Set target on some of the joints
                # x = np.random.uniform(low=0.0, high=1.0)
                # target = torch.from_numpy(np.array([
                #     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                #     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                # ])).to(self.device)
                # target = target[None, :]

            elif self.control_mode == 'static':
                target = torch.tensor([self.init_pose], dtype=torch.float, device=self.device)
                action_buf = prev_action_buf.clone()

            elif self.control_mode == 'use_csv_joints':
                # For replaying a trajectory
                action = self.get_action_csv(counter)
                target = torch.clip(action, self.allegro_dof_lower, self.allegro_dof_upper)
                action_buf = prev_action_buf.clone()

            else:
                raise ValueError(f'Control mode {control_mode} is not recognised.')

            # interact with the hardware
            commands = target.cpu().numpy()[0]
            commands = _action_hora2allegro(commands)
            self.allegro.command_joint_position(commands)
            ros_rate.sleep()  # keep 20 Hz command
            # get o_{t+1}

            joint_pos, torques = self.allegro.poll_joint_position(wait=True)      # closer to control rate if wait=False
            t = rospy.Time.now().to_sec()
            # print([f"{num:.{4}f}" for num in joint_pos])
            # print('Control rate: ', t - t_prev)
            t_prev = t

            fingertip_pos, fingertip_orn = self.allegro.poll_fingertip_pose()
            # print(tcp_pos[0])

            joint_pos = _joint_allegro2sim(joint_pos)
            joint_pos = torch.from_numpy(joint_pos.astype(np.float32)).cuda()
            # print(obses)
            fingertip_pos, fingertip_orn = _fingertip_allegro2sim(fingertip_pos, fingertip_orn)
            fingertip_pos = torch.from_numpy(fingertip_pos.astype(np.float32)).cuda().reshape(self._dims.FingertipPosDim.value)
            fingertip_orn = canonicalise_quat(torch.from_numpy(fingertip_orn.astype(np.float32)).cuda()).reshape(self._dims.FingertipOrnDim.value)

            self.add_to_csv(joint_pos, fingertip_pos, fingertip_orn, action, 
                            action_buf, prev_action_buf, target, counter)
            counter += 1
            
            if counter > self.max_steps:
                done = True

        # Close the connection
        print('Finished rotating and disconnecting....')
        self.close()

        # save data
        if not self.exit_flag:
            print(f'Saving Data to {self.csv_filename}')
            self.df.to_csv(self.csv_filename, index=False)

if __name__ == '__main__':
    # control_mode = 'sample_action'
    control_mode = 'use_csv_joints'
    # control_mode = 'use_csv_action'
    # control_mode = 'static'
    # control_mode = 'cosine'

    # sample_name = 'sample_palm_up'
    # sample_name = 'sample_palm_down'
    # sample_name = 'sample_thumb_up'
    sample_name = 'sample_thumb_down'
    # sample_name = 'sample_base_up'
    # sample_name = 'sample_base_down'

    agent = HardwarePlayer(control_mode, sample_name)
    agent.deploy()