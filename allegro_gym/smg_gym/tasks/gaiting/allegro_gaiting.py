"""
Train:
python train.py task=smg_gaiting headless=True

# train low env num
python train.py task=smg_gaiting task.env.num_envs=8 headless=False train.params.config.horizon_length=1024  train.params.config.minibatch_size=32

Test:
python train.py task=smg_gaiting task.env.num_envs=8 test=True headless=False checkpoint=runs/smg_gaiting/nn/smg_gaiting.pth
"""

import torch
import numpy as np
from collections import deque

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym import gymutil

from isaacgym.torch_utils import to_torch
from isaacgym.torch_utils import quat_mul
from isaacgym.torch_utils import quat_rotate
from isaacgym.torch_utils import quat_rotate_inverse
from isaacgym.torch_utils import quat_from_angle_axis
from isaacgym.torch_utils import torch_rand_float
from isaacgym.torch_utils import normalize

from smg_gym.utils.torch_jit_utils import torch_random_dir, torch_random_dir_in_range
from smg_gym.utils.torch_jit_utils import torch_random_cardinal_dir
from smg_gym.tasks.rewards import compute_reward
from smg_gym.tasks.base_allegro import BaseAllegro

from smg_gym.utils.ppo_adapt_utils.misc import tprint
from smg_gym.utils.ppo_adapt_utils.misc import LinearSchedule
class AllegroGaiting(BaseAllegro):

    def __init__(
        self,
        cfg,
        sim_device,
        graphics_device_id,
        headless
    ):
        """
        Obs:
            joint_pos: 16
            joint_vel: 16
            joint_eff: 16
            fingertip_pos: 12
            fingertip_orn: 16
            latest_action: 16
            prev_action: 16
            bool_tip_contacts: 4
            tip_contact_forces: 12
            ft_sensor_contact_forces: 9
            ft_sensor_contact_torques: 9
            tip_contact_positions: 9
            tip_contact_normals: 9
            tip_contact_force_magnitudes: 3
            object_pos: 3
            object_orn: 4
            object_kps: 18
            object_linvel: 3
            object_angvel: 3
            goal_pos: 3
            goal_orn: 4
            goal_kps: 18
            active_quat: 4
            pivot_axel_vec: 3
            pivot_axel_pos: 3
        max_total = 156
        """

        cfg["env"]["numObservations"] = self.calculate_buffer_size(cfg["enabled_obs"])* cfg["enabled_obs"]["n_timesteps"]
        cfg["env"]["numObservationSteps"] = cfg["enabled_obs"]["n_timesteps"]

        if cfg["asymmetric_obs"]:
            cfg["env"]["numStates"] = self.calculate_buffer_size(cfg["enabled_states"])

        if cfg["priv_obs"]:
            cfg["env"]["numPrivObs"] = self.calculate_buffer_size(cfg["enabled_priv_obs"])

        if cfg["history_obs"]:
            cfg["env"]["historyObsSize"] = (cfg["enabled_history_obs"]['history_obs_len'], self.calculate_buffer_size(cfg["enabled_history_obs"]))
        
        if cfg["env"]["enable_vision_camera"]:
            if cfg["env"]["vision_modality"] == 'rgb':
                cfg["env"]["visionObsSize"] = (3, cfg["env"]["camera_img_width"], cfg["env"]["camera_img_height"])
            elif cfg["env"]["vision_modality"] == 'depth':
                cfg["env"]["visionObsSize"] = (1, cfg["env"]["camera_img_width"], cfg["env"]["camera_img_height"])

        cfg["env"]["numActions"] = self._dims.ActionDim.value

        # target vars
        self.rotate_increment_degrees = cfg["env"]["rotateIncrementDegrees"]
        default_pivot_axel = np.array(cfg["env"]["default_pivot_axel"])
        self.default_pivot_axel = default_pivot_axel/np.linalg.norm(default_pivot_axel)
        self.align_pivot_with_symmetry = cfg["env"]["align_pivot_with_symmetry"]

        # termination vars
        self.max_episode_length = cfg["env"]["episode_length"]
        self.evaluate = cfg['on_evaluation'] 

        # task specific randomisation params
        self.rand_pivot_pos = cfg["rand_params"]["rand_pivot_pos"]
        self.rand_pivot_axel = cfg["rand_params"]["rand_pivot_axel"]
        self.rand_pivot_axel_limit = cfg["rand_params"]["rand_pivot_axel_limit"]
        self.rand_gravity = cfg["rand_params"]["rand_gravity"]
        self.rand_gravity_freq = cfg["rand_params"]["rand_gravity_freq"]
        self.last_rand_gravity_step = -1

        # Curriculum params
        self.curriculum_params = cfg["curriculum"]
        self.axis_curriculum_params = cfg["curriculum"].get("rotation_axis", None)
        self.obs_masking_curriculum_params = cfg["curriculum"].get("obs_masking", None)
        self.reward_curriculum_params = cfg["curriculum"].get("reward_curriculum", None)
        self.gravity_curriculum_params = cfg["curriculum"].get("gravity_curriculum", None)
        
        # Full training steps
        self.max_iterations = cfg["env"]["max_iterations"]

        super(AllegroGaiting, self).__init__(
            cfg,
            sim_device,
            graphics_device_id,
            headless
        )

        # super().__init__(cfg=cfg, rl_device=None, sim_device=sim_device, graphics_device_id=graphics_device_id, headless=headless, virtual_screen_capture=None, force_render=None)


        self._setup_pivot_point()
        self._setup_curriculum()
        self._setup_evaluation()


    def _setup_pivot_point(self):

        # fixed vars (for visualisation)
        self.pivot_line_scale = 0.2
        self.pivot_axel_p1 = to_torch(self.default_goal_pos, dtype=torch.float,
                                      device=self.device).repeat((self.num_envs, 1))

        # vars that change on reset (with randomisation)
        self.pivot_point_pos_offset = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_point_pos = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_point_orn = torch.zeros(size=(self.num_envs, 4), device=self.device)

        self.rel_pivot_point_pos = torch.tensor([0.25, 0.0, 0.0], dtype=torch.float, device=self.device).repeat(self.num_envs, 1)
        self.rel_pivot_point_orn = torch.tensor([ 0.5, -0.5, 0.5, -0.5], dtype=torch.float, device=self.device).repeat(self.num_envs, 1)

        self.pivot_axel_worldframe = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_axel_pivotframe = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_axel_workframe = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_axel_objframe = torch.zeros(size=(self.num_envs, 3), device=self.device)

        # get indices of pivot points
        self.pivot_point_body_idxs = self._get_pivot_point_idxs(self.envs[0], self.hand_actor_handles[0])

        # amount by which to rotate
        self.rotate_increment = torch.ones(size=(self.num_envs, ), device=self.device) * \
            self.rotate_increment_degrees * np.pi / 180
        # self.rotate_increment = torch_rand_float(30, 45, (self.num_envs, 1), device=self.device).squeeze() * torch.pi / 180

        # Define symmetrical axis in object frame
        self.obj_sym_param = to_torch([[0, 1, 0, 0], [0, -1, 0, 0], [1, 1, 0, 0]], dtype=torch.float, device=self.device)
        self.rotate_sym_to_pivot_quat = torch.zeros(size=(self.num_envs, 4), device=self.device)
        self.rotate_pivot_to_sym_quat = torch.zeros(size=(self.num_envs, 4), device=self.device)
        self.desired_obj_sym_axel = torch.zeros(size=(self.num_envs, 4), device=self.device)

    def _setup_curriculum(self):
        
        self.eval_success_queue = torch.zeros(self.curriculum_params['eval_num'], dtype=torch.float, device=self.device)

        if self.rand_pivot_axel == 'full_rand' and self.axis_curriculum_params:
            self.rand_pivot_axel_limit = self.axis_curriculum_params['initial_value'] 
            self.prev_axis_cur_update_step = 0

        if self.obs_masking_curriculum_params:
            self.masking_ratio_schedule = LinearSchedule(start_round=self.obs_masking_curriculum_params['masking_ratio']['start_step'],
                                                        end_round=self.obs_masking_curriculum_params['masking_ratio']['end_step'])
            self.masked_goal_orn = to_torch([0.0, 0.0, 0.0, 1.0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
            # self.masking_ratio = self.obs_masking_curriculum_params['masking_ratio']['initial_value']
            # self.prev_obs_masking_update_step = 0
            # print('Masking ratio is {}'.format(self.masking_ratio))
            
            # For testing mode, masking curriculum is off, masking is either on or off
            if self.obs_masking_curriculum_params['masking']:
                self.rand_obs_masking_envs = torch.ones((self.num_envs, 1), device=self.device, dtype=torch.bool)
            else:
                self.rand_obs_masking_envs = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.bool)

        if self.reward_curriculum_params:
            self.reward_curriculum = self.reward_curriculum_params['active']
            self.min_success_reward_update = self.reward_curriculum_params['min_success_update']
            self.max_success_reward_update = self.reward_curriculum_params['max_success_update']
        else:
            self.reward_curriculum = False
            self.min_success_reward_update = 0.0
            self.max_success_reward_update = 0.0

        if self.gravity_curriculum_params:
            self.gravity_curriculum = self.gravity_curriculum_params['active']
            self.gravity_update_freq = self.gravity_curriculum_params['update_freq']
            self.min_success_gravity_update = self.gravity_curriculum_params['min_success_update']
            self.max_success_gravity_update = self.gravity_curriculum_params['max_success_update']
        else:
            self.gravity_curriculum = False
            self.gravity_update_freq = 0.0
            self.min_success_gravity_update = 0.0
            self.max_success_gravity_update = 0.0

    def _setup_evaluation(self):

        # Evluation metrics
        self.stat_sum_rewards = 0
        self.stat_sum_episode_length = 0
        self.stat_sum_rotation_counts = 0
        self.stat_succeses = 0
        self.env_evaluated = 0
        self.max_evaluate_envs = 50000

    def _get_pivot_point_idxs(self, env, hand_actor_handle):

        hand_body_names = self.gym.get_actor_rigid_body_names(env, hand_actor_handle)
        body_names = [name for name in hand_body_names if 'pivot_point' in name]
        body_idxs = [self.gym.find_actor_rigid_body_index(
            env, hand_actor_handle, name, gymapi.DOMAIN_ENV) for name in body_names]

        return body_idxs

    def reset_target_axis(self, env_ids_for_reset):
        """Set target axis to rotate the object about."""

        num_envs_to_reset = len(env_ids_for_reset)

        # get base pose of pivot point.
        # pivot_states = self.rigid_body_tensor[env_ids_for_reset, self.pivot_point_body_idxs, :]
        # pivot_point_pos = pivot_states[..., 0:3]
        # pivot_point_orn = pivot_states[..., 3:7]

        pivot_point_pos = self.frame_to_world_pos(self.rel_pivot_point_pos[env_ids_for_reset], 
                                                  self.base_hand_pos[env_ids_for_reset], 
                                                  self.base_hand_orn[env_ids_for_reset])
        pivot_point_orn = self.frame_to_world_orn(self.rel_pivot_point_orn[env_ids_for_reset], 
                                                  self.base_hand_orn[env_ids_for_reset])

        # randomise position of pivot point
        if self.randomize and self.rand_pivot_pos:
            self.pivot_point_pos_offset[env_ids_for_reset, :] = torch_rand_float(
                -0.025, 0.025,
                (num_envs_to_reset, 3),
                device=self.device
            )
        else:
            self.pivot_point_pos_offset[env_ids_for_reset, :] = to_torch(
                [0.0, 0.0, 0.0], dtype=torch.float, device=self.device).repeat((num_envs_to_reset, 1))

        self.pivot_point_pos[env_ids_for_reset, :] = pivot_point_pos + self.pivot_point_pos_offset[env_ids_for_reset, :]
        self.pivot_point_orn[env_ids_for_reset, :] = pivot_point_orn

        # set the default axel direction
        self.pivot_axel_workframe[env_ids_for_reset, :] = to_torch(
            self.default_pivot_axel,
            dtype=torch.float,
            device=self.device
        ).repeat((num_envs_to_reset, 1))

        # randomise direction of pivot axel
        if self.randomize and self.rand_pivot_axel != 'none':
            if self.rand_pivot_axel == 'full_rand' and not self.axis_curriculum_params:
                self.pivot_axel_workframe[env_ids_for_reset, :] = torch_random_dir(
                    num_envs_to_reset,
                    device=self.device
                )
                
            elif self.rand_pivot_axel == 'cardinal':
                self.pivot_axel_workframe[env_ids_for_reset, :] = torch_random_cardinal_dir(
                    num_envs_to_reset,
                    device=self.device
                )
            elif self.rand_pivot_axel == 'object_cardinal':
                pivot_axel_objframe = torch_random_cardinal_dir(
                    num_envs_to_reset,
                    device=self.device
                )
                pivot_axel_objframe = pivot_axel_objframe.unsqueeze(0) if pivot_axel_objframe.dim() == 1 else pivot_axel_objframe
                pivot_axel_worldframe = quat_rotate(self.init_obj_orn[env_ids_for_reset, :], pivot_axel_objframe)
                self.pivot_axel_workframe[env_ids_for_reset, :]  = quat_rotate_inverse(
                    self.pivot_point_orn[env_ids_for_reset, :], pivot_axel_worldframe)

            elif self.rand_pivot_axel == 'rand_in_limit' or (self.rand_pivot_axel == 'full_rand' and self.axis_curriculum_params):
                self.pivot_axel_workframe[env_ids_for_reset, :] = torch_random_dir_in_range(
                    num_envs_to_reset,
                    range_moderator=self.rand_pivot_axel_limit,
                    device=self.device
                )
            
            else:
                msg = f"Invalid random pivot axel setting: {self.rand_pivot_axel}"
                print(msg)
                raise ValueError(msg)
                
        self.pivot_axel_worldframe[env_ids_for_reset, :] = quat_rotate(
            pivot_point_orn, self.pivot_axel_workframe[env_ids_for_reset, :])

        # find the same pivot axel in the object frame
        obj_base_orn = self.root_state_tensor[self.obj_indices, 3:7]
        self.pivot_axel_objframe[env_ids_for_reset] = quat_rotate_inverse(
            obj_base_orn[env_ids_for_reset], self.pivot_axel_worldframe[env_ids_for_reset, :])
        
        # Find the desired axis of symmetry or plane and set new pivot axis of rotation in object frame
        if self.align_pivot_with_symmetry:
            angle_rot = []
            axis_rot =  []
            pivot_axel_objframe_normalised = normalize(self.pivot_axel_objframe[env_ids_for_reset])

            for sym_param in self.obj_sym_param:
                axel = sym_param[1:].repeat((num_envs_to_reset, 1))
                
                # Calculate axis angle rotation required for symmetrical axis
                if sym_param[0] == 0:
                    angle_rot.append(torch.arccos(torch.sum(axel * pivot_axel_objframe_normalised, dim=-1)))
                    axis_rot.append(torch.cross(axel, pivot_axel_objframe_normalised))

                # Calculate axis angle rotation required for symmetrical plane
                if sym_param[0] == 1:
                    angle_rot.append(torch.pi/2 - torch.arccos(torch.sum(axel * pivot_axel_objframe_normalised, dim=-1)))
                    axis_rot.append(torch.cross(pivot_axel_objframe_normalised, axel))

            angle_rot = torch.stack(angle_rot, dim=-1)
            axis_rot = torch.stack(axis_rot, dim=-1)
            
            # Find symmetrical axel or plane with minimum angle of rotation and set new axis of rotation
            idx = torch.argmin(torch.abs(angle_rot), dim=-1) 
            angle_rot = angle_rot[torch.arange(num_envs_to_reset), idx]
            axis_rot = axis_rot[torch.arange(num_envs_to_reset), :, idx]

            self.rotate_sym_to_pivot_quat[env_ids_for_reset] = quat_from_angle_axis(angle_rot, axis_rot)
            self.rotate_pivot_to_sym_quat[env_ids_for_reset] = quat_from_angle_axis(-angle_rot, axis_rot)

            # self.pivot_axel_objframe[env_ids_for_reset] = self.obj_sym_axis[idx]        
            self.pivot_axel_objframe[env_ids_for_reset] = quat_rotate(self.rotate_pivot_to_sym_quat[env_ids_for_reset], 
                                                                      self.pivot_axel_objframe[env_ids_for_reset])
            
            self.desired_obj_sym_axel[env_ids_for_reset] = self.obj_sym_param[idx]

            # Align symmetry axel to the pivot axel
            self.root_state_tensor[
                self.goal_indices[env_ids_for_reset], 3:7
            ] = quat_mul(self.goal_base_orn, self.rotate_sym_to_pivot_quat)[env_ids_for_reset, :]
            self.goal_base_orn = self.root_state_tensor[self.goal_indices, 3:7]

    def reset_target_pose(self, goal_env_ids_for_reset):
        """
        Reset target pose to initial pose of the object.
        """

        self.root_state_tensor[
            self.goal_indices[goal_env_ids_for_reset], 3:7
        ] = self.root_state_tensor[self.obj_indices[goal_env_ids_for_reset], 3:7]

        self.goal_base_pos = self.root_state_tensor[self.goal_indices, 0:3]
        self.goal_base_orn = self.root_state_tensor[self.goal_indices, 3:7]

    def rotate_target_pose(self, goal_env_ids_for_reset):
        """
        Rotate the target pose around the pivot axel.
        """
        # rotate goal pose
        # self.rotate_increment = torch_rand_float(30, 45, (self.num_envs, 1), device=self.device).squeeze() * torch.pi / 180
        rotate_quat = quat_from_angle_axis(self.rotate_increment, self.pivot_axel_objframe)

        self.root_state_tensor[
            self.goal_indices[goal_env_ids_for_reset], 3:7
        ] = quat_mul(self.goal_base_orn, rotate_quat)[goal_env_ids_for_reset, :]
        self.reset_goal_buf[goal_env_ids_for_reset] = 0

    def apply_param_randomization(self):
        """
        Apply randomization to the environment parameters.
        """
        
        # Randomize gravity
        prop = self.gym.get_sim_params(self.sim)
        if self.randomize and self.rand_gravity:
            self.gravity = 9.81 * torch_random_dir(1, device=self.device)[0]
            prop.gravity = gymapi.Vec3(*self.gravity)
            self.gym.set_sim_params(self.sim, prop)

    def apply_randomization(self, env_ids_for_reset):
        """
        Apply randomization to reset environments
        """

        num_envs_to_reset = len(env_ids_for_reset)

        # Apply random gravity direction 
        if self.rand_forces: 
            self.current_force_apply_axis[env_ids_for_reset, :] = torch_random_dir(num_envs_to_reset, device=self.device)
            # self.current_force_apply_axis = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        else:
            self.current_force_apply_axis[env_ids_for_reset, :] = normalize(self.gravity)

        # Apply random masses using forces
        if self.rand_obj_mass and self.rand_forces:
            self.applied_obj_masses[env_ids_for_reset, :] = torch_rand_float(self._object_properties["object_mass"].rand_llim, 
                                                                             self._object_properties["object_mass"].rand_ulim,
                                                                             (num_envs_to_reset, 1), device=self.device)
        else:
            self.applied_obj_masses[env_ids_for_reset, :] = self.obj_masses[env_ids_for_reset, :].clone()

    def apply_forces(self):
        '''
        Apply randomisation forces to the object 
        '''

        # Apply constant gravity forces to object as a scale of its mass
        if self.rand_forces: 
            self.applied_forces[:, self.obj_body_idx, :] = self.current_force_apply_axis * self.applied_obj_masses * self.force_scale * 10

            # Apply constant gravity forces to links to represent gravity effects
            if self.hand_gravity_forces:
                gravity_force_vector = self.current_force_apply_axis.clone().unsqueeze(1).repeat(1, self._dims.ActionDim.value, 1)
                self.applied_forces[:, self.joint_link_idx, :] = gravity_force_vector * self.link_masses * self.force_scale * 10
        else:
            self.applied_forces[:, self.obj_body_idx, :] = 0.0
            self.applied_forces[:, self.joint_link_idx, :] = 0.0
            self.current_force_apply_axis[:] = normalize(self.gravity)

        # Apply diturbances to the object
        if self.rand_disturbances:
            self.disturbance_force *= self.disturbance_force_decay
            prob = torch_rand_float(0.0, 1.0, (self.num_envs, 1), device=self.device).squeeze(-1)
            disturb_env_ids = (prob < self.disturbance_force_prob).nonzero(as_tuple=False).squeeze(-1)
            self.disturbance_force[disturb_env_ids] = torch.randn((len(disturb_env_ids), 3), device=self.device) * self.applied_obj_masses[disturb_env_ids] * self.disturbance_force_scale
            self.applied_forces[:, self.obj_body_idx, :] += self.disturbance_force

        if self.rand_forces or self.rand_disturbances:
            self.gym.apply_rigid_body_force_tensors(self.sim, 
                                            gymtorch.unwrap_tensor(self.applied_forces), 
                                            None, 
                                            gymapi.ENV_SPACE)
            

    def update_curriculum(self, env_ids_for_reset):
        '''
        Update the curriculum based on average rotation counts
        '''
        n_envs_resets = len(env_ids_for_reset)
        self.eval_success_queue = torch.cat([self.eval_success_queue[n_envs_resets:], self.rotation_counts[env_ids_for_reset]])
        if self.rand_pivot_axel == 'full_rand' and self.axis_curriculum_params:
            if self.eval_success_queue.mean() > self.axis_curriculum_params['min_success_update'] and \
                (self.total_env_steps - self.prev_axis_cur_update_step) > self.axis_curriculum_params['min_frame_update']: 
                self.rand_pivot_axel_limit = min(self.rand_pivot_axel_limit +self.axis_curriculum_params['delta_value'], 
                                                self.axis_curriculum_params['final_value'])
                self.prev_axis_cur_update_step = self.total_env_steps 
                print('Updated axis curriculum to {} at step {}'.format(self.rand_pivot_axel_limit, self.total_env_steps))

        if self.obs_masking_curriculum_params:
            if not self.obs_masking_curriculum_params['masking']:
                # if self.masking_ratio > 0.5:
                # Adaptive curriculum for obs masking
                # if self.eval_success_queue.mean() > self.obs_masking_curriculum_params['masking_ratio']['min_success_update'] and \
                #     (self.total_env_steps - self.prev_obs_masking_update_step) > self.obs_masking_curriculum_params['masking_ratio']['min_frame_update']: 
                #     self.masking_ratio = min(self.masking_ratio + self.obs_masking_curriculum_params['masking_ratio']['delta_value'], 
                #                             self.obs_masking_curriculum_params['masking_ratio']['final_value'])
                #     self.prev_obs_masking_update_step = self.total_env_steps
                #     print('Step {}, updating masking ratio: {}'.format(self.total_env_steps, self.masking_ratio)) 
                #     self.rand_obs_masking_envs = torch_rand_float(0.0, 1.0, (self.num_envs, 1), device=self.device) > (1 - self.masking_ratio)

                # Linear schedule for obs masking
                masking_ratio = self.masking_ratio_schedule(self.total_env_steps)
                self.rand_obs_masking_envs = torch_rand_float(0.0, 1.0, (self.num_envs, 1), device=self.device) > masking_ratio
            else:
                masking_ratio = 0.0
                self.rand_obs_masking_envs = torch_rand_float(0.0, 1.0, (self.num_envs, 1), device=self.device) > masking_ratio

            if (self.total_env_steps / self.num_envs) % 1000 == 0:
                print('Step {}, masking ratio: {}'.format(self.total_env_steps, masking_ratio))

        rotation_eval = self.eval_success_queue.mean()

        if self.gravity_curriculum:
            if (self.total_steps % self.gravity_update_freq) == 0:
                prop = self.gym.get_sim_params(self.sim)
                self.lambda_gravity = min(1.0, max(0.0000000000001, (rotation_eval - self.min_success_gravity_update)/(self.max_success_gravity_update - self.min_success_gravity_update)))
                gravity = (0, 0, self.lambda_gravity  * -9.81)
                prop.gravity = gymapi.Vec3(*gravity)
                self.gym.set_sim_params(self.sim, prop)
        else:
            self.lambda_gravity = 1.0

        # calculate reward curriculum based on rotation_eval 
        if self.reward_curriculum:
            self.lambda_reward_curriculum = min(1.0, max(0.0, (rotation_eval - self.min_success_reward_update)/(self.max_success_reward_update - self.min_success_reward_update)))
        else:
            self.lambda_reward_curriculum = 1.0

        if self.total_steps % 1000 == 0:
            print("Rotation eval at step {}: {:.4}, lambda_reward_curriculum: {:.4} gravity_curriculum: {:.4}".format(
                self.total_steps, rotation_eval, self.lambda_reward_curriculum, self.lambda_gravity))


    def apply_resets(self):
        """
        Logic for applying resets
        """

        # Randomizing simulation parameters (e.g gravity), applied to all envs
        if self.randomize and (self.total_env_steps % self.randomize_param_freq == 0):
            self.apply_param_randomization()

        # If randomizing, apply on env resets
        if self.apply_dr:
            self.randomize_buf = self.domain_randomizer.apply_domain_randomization(
                randomize_buf=self.randomize_buf,
                reset_buf=self.reset_buf,
                sim_initialized=self.sim_initialized
            )

        env_ids_for_reset = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        goal_env_ids_for_reset = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)

        # randomly select from loaded grasps
        if self.cfg["env"]["use_cached_grasps"]:
            self.sampled_pose_idx = np.random.randint(self.max_cached_grasp_size, size=len(env_ids_for_reset))

        actor_root_state_reset_indices = []

        # nothing to reset
        if len(env_ids_for_reset) == 0 and len(goal_env_ids_for_reset) == 0:
            return None

        # reset envs
        if len(env_ids_for_reset) > 0:
            self.reset_hand(env_ids_for_reset)
            self.reset_object(env_ids_for_reset)
            self.reset_target_pose(env_ids_for_reset)
            self.reset_target_axis(env_ids_for_reset)
            self.rotate_target_pose(env_ids_for_reset)
            self.apply_randomization(env_ids_for_reset)
            self.update_curriculum(env_ids_for_reset)
            actor_root_state_reset_indices.append(self.obj_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.goal_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.hand_indices[env_ids_for_reset])

        # reset goals
        if len(goal_env_ids_for_reset) > 0:
            self.rotate_target_pose(goal_env_ids_for_reset)
            actor_root_state_reset_indices.append(self.goal_indices[goal_env_ids_for_reset])

        # set the root state tensor to reset object and goal pose
        # has to be done together for some reason...
        reset_indices = torch.unique(
            torch.cat(actor_root_state_reset_indices)
        ).to(torch.int32)

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(reset_indices),
            len(reset_indices)
        )

        # reset buffers
        self.progress_buf[env_ids_for_reset] = 0
        self.action_buf[env_ids_for_reset] = 0
        self.prev_action_buf[env_ids_for_reset] = 0
        self.accum_rew_buf[env_ids_for_reset] = 0
        self.reset_buf[env_ids_for_reset] = 0
        self.successes[env_ids_for_reset] = 0
        self.rotation_counts[env_ids_for_reset] = 0
        self.history_obs_buf[env_ids_for_reset] = 0
        self.at_reset_buf[env_ids_for_reset] = 1
        self.applied_forces[env_ids_for_reset] = 0.0
        self.disturbance_force[env_ids_for_reset] = 0.0
        self.prev_net_tip_contact_forces[env_ids_for_reset] = 0.0

    def fill_observation_buffer(self):
        """
        Fill observation buffer.
        shape = (num_envs, num_obs)
        """

        current_obs_buf = torch.zeros((self.num_envs, self.num_obs_per_step), device=self.device, dtype=torch.float)
        prev_obs_buf = self.obs_buf[:, self.num_obs_per_step:].clone()

        # fill obs buffer with observations shared across tasks.
        obs_cfg = self.cfg["enabled_obs"]
        start_offset, end_offset = self.standard_fill_buffer(current_obs_buf, obs_cfg)

        # target pivot axel vec
        if obs_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            current_obs_buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # target pivot axel pos
        if obs_cfg["pivot_axel_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            current_obs_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset

        # desired symmetrical pivot axel
        if obs_cfg["desired_sym_pivot_axel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value + 1
            current_obs_buf[:, start_offset:end_offset] = self.desired_obj_sym_axel

        # Append current obs to the history
        self.obs_buf[:] = torch.cat([prev_obs_buf, current_obs_buf], dim=1)

        # refill the initialized buffers
        reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.obs_buf[reset_env_ids, :] = current_obs_buf[reset_env_ids].clone().repeat(1, self._num_observation_steps)

        return self.obs_buf

    def fill_states_buffer(self):
        """
        Fill states buffer.
        shape = (num_envs, num_obs)
        """
        # if states spec is empty then return
        if not self.cfg["asymmetric_obs"]:
            return

        # fill obs buffer with observations shared across tasks.
        states_cfg = self.cfg["enabled_states"]
        start_offset, end_offset = self.standard_fill_buffer(self.states_buf, states_cfg)

        # target pivot axel vec
        if states_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            self.states_buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # target pivot axel pos
        if states_cfg["pivot_axel_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            self.states_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset

        # desired symmetrical pivot axel
        if states_cfg["desired_sym_pivot_axel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value + 1
            self.states_buf[:, start_offset:end_offset] = self.desired_obj_sym_axel

        return self.states_buf
    
    def fill_priv_obs_buffer(self):
        """
        Fill priviliged obs buffer.
        shape = (num_envs, num_priv_obs)
        """
        # if states spec is empty then return
        if not self.cfg["priv_obs"]:
            return

        # fill obs buffer with observations shared across tasks.
        priv_obs_cfg = self.cfg["enabled_priv_obs"]
        start_offset, end_offset = self.standard_fill_buffer(self.priv_obs_buf, priv_obs_cfg)

        # Add any additional observations here
        # target pivot axel vec
        if priv_obs_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            self.priv_obs_buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # target pivot axel pos
        if priv_obs_cfg["pivot_axel_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            self.priv_obs_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset

        # desired symmetrical pivot axel
        if priv_obs_cfg["desired_sym_pivot_axel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value + 1
            self.priv_obs_buf[:, start_offset:end_offset] = self.desired_obj_sym_axel

        return self.priv_obs_buf

    def fill_history_obs_buffer(self):
        """
        Fill priviliged obs buffer.
        shape = (num_envs, num_priv_obs)
        """
        # if states spec is empty then return
        if not self.cfg["history_obs"]:
            return
        
        current_obs_buf = torch.zeros((self.num_envs, self.history_obs_size[1]), device=self.device, dtype=torch.float)
        prev_obs_buf = self.history_obs_buf[:, 1:].clone()

        # fill obs buffer with observations shared across tasks.
        history_obs_cfg = self.cfg["enabled_history_obs"]
        start_offset, end_offset = self.standard_fill_buffer(current_obs_buf, history_obs_cfg)

        # Add any additional observations here
        # target pivot axel vec
        if history_obs_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            current_obs_buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # target pivot axel pos
        if history_obs_cfg["pivot_axel_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            current_obs_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset

        # desired symmetrical pivot axel
        if history_obs_cfg["desired_sym_pivot_axel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value + 1
            current_obs_buf[:, start_offset:end_offset] = self.desired_obj_sym_axel
            
        # print(f'History_obs shape in fill_history_obs_buffer: {self.history_obs_buf.shape}')
            
        # Append current obs to the history
        current_obs_buf = current_obs_buf.unsqueeze(1)
        self.history_obs_buf[:] = torch.cat([prev_obs_buf, current_obs_buf], dim=1)

        # refill the initialized buffers
        reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.history_obs_buf[reset_env_ids, :] = current_obs_buf[reset_env_ids].clone()
        
        # print(f'History_obs shape at end of fill_history_obs_buffer: {self.history_obs_buf.shape}')

        return self.history_obs_buf
    
    # #! From LLM
    # def fill_history_obs_buffer(self):
    #     if not self.cfg["history_obs"]:
    #         print("History observations are disabled.")
    #         return
        
    #     current_obs_buf = torch.zeros((self.num_envs, self.history_obs_size[1]), device=self.device, dtype=torch.float)
    #     prev_obs_buf = self.history_obs_buf[:, 1:].clone()
        
    #     history_obs_cfg = self.cfg["enabled_history_obs"]
    #     start_offset, end_offset = self.standard_fill_buffer(current_obs_buf, history_obs_cfg)
    #     print(f"After standard fill: start_offset={start_offset}, end_offset={end_offset}")
        
    #     # Add any additional observations here
    #     if history_obs_cfg["pivot_axel_vec"]:
    #         start_offset = end_offset
    #         end_offset = start_offset + self._dims.VecDim.value
    #         current_obs_buf[:, start_offset:end_offset] = self.pivot_axel_workframe
    #         print(f"Filled pivot_axel_vec from {start_offset} to {end_offset}")
        
    #     if history_obs_cfg["pivot_axel_pos"]:
    #         start_offset = end_offset
    #         end_offset = start_offset + self._dims.PosDim.value
    #         current_obs_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset
    #         print(f"Filled pivot_axel_pos from {start_offset} to {end_offset}")
        
    #     if history_obs_cfg["desired_sym_pivot_axel"]:
    #         start_offset = end_offset
    #         end_offset = start_offset + self._dims.VecDim.value + 1
    #         current_obs_buf[:, start_offset:end_offset] = self.desired_obj_sym_axel
    #         print(f"Filled desired_sym_pivot_axel from {start_offset} to {end_offset}")
        
    #     # Append current obs to the history
    #     current_obs_buf = current_obs_buf.unsqueeze(1)
    #     self.history_obs_buf[:] = torch.cat([prev_obs_buf, current_obs_buf], dim=1)
    #     print(f"Updated history buffer shape: {self.history_obs_buf.shape}")
        
    #     # Refill the initialized buffers for reset environments
    #     reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
    #     if reset_env_ids.numel() > 0:
    #         self.history_obs_buf[reset_env_ids, :] = current_obs_buf[reset_env_ids].clone()
    #         print(f"Reset history buffer for env_ids: {reset_env_ids}")
        
    #     return self.history_obs_buf

    
    def post_process_observations(self):
        super().post_process_observations()

        # Apply linear schedule on active quat observation, replace active quat with zeros for some envs
        if self.obs_masking_curriculum_params:
            # active quaternion masking to zero
            # self.active_quat = torch.where(self.rand_obs_masking_envs[[:, None], torch.zeros_like(self.active_quat), self.active_quat)
            # self.active_quat = torch.where(self.rand_obs_masking_envs, torch.ones_like(self.active_quat), self.active_quat)
            
            # active quaternion masking slowly to represent obj orn
            # self.goal_base_orn = torch.where(self.rand_obs_masking_envs, self.masked_goal_orn, self.goal_base_orn)
            # self.active_quat = self.canonicalise_quat(quat_mul(self.obj_base_orn, quat_conjugate(self.goal_base_orn)))

            # Mask the goal orn observation
            self.goal_base_orn = torch.where(self.rand_obs_masking_envs, self.masked_goal_orn, self.goal_base_orn)

        # Add noise to goal orn
        # self.goal_base_orn += torch_rand_noise(0.002, (self.num_envs, 4), device=self.device)

    def align_variables(self):
        # Standard buffers
        self.rew_buf = self.rew_buf
        self.reset_buf = self.reset_buf
        self.progress_buf = self.progress_buf
        self.reset_goal_buf = self.reset_goal_buf
        self.successes = self.successes
        self.consecutive_successes = self.consecutive_successes
        self.rotation_counts = self.rotation_counts
        self.rotation_eval = self.eval_success_queue.mean()

        # Curriculum
        self.lambda_reward_curriculum = self.lambda_reward_curriculum

        # Termination and success criteria
        self.max_episode_length = self.cfg["env"]["episode_length"]
        self.fall_reset_dist = self.cfg["env"]["fall_reset_dist"]
        self.axis_deviat_reset_dist = self.cfg["env"]["axis_deviat_reset_dist"]
        self.success_tolerance = self.cfg["env"]["success_tolerance"]
        self.av_factor = self.cfg["env"]["av_factor"]

        # Success criteria
        self.obj_kps = self.obj_kp_positions_centered
        self.centered_goal_kp_pos = self.goal_kp_positions_centered - \
            self.pivot_point_pos_offset.unsqueeze(1).repeat(1, self.n_keypoints, 1)
        self.reach_goal_bonus = self.cfg["env"]["reach_goal_bonus"]
        self.early_reset_penalty = self.cfg["env"]["early_reset_penalty"]

        # Precision grasping reward
        self.tip_object_contacts = self.tip_object_contacts
        self.n_tip_contacts = self.n_tip_contacts
        self.n_non_tip_contacts = self.n_non_tip_contacts
        self.n_good_contacts = self.n_good_contacts
        self.fingertip_obj_pos = self.fingertip_pos - self.obj_base_pos.unsqueeze(1).repeat(1, self._dims.NumFingers.value, 1)
        self.finger_tip_obj_dist = torch.norm(self.fingertip_obj_pos, p=2, dim=-1)
        self.contact_pose = self.tip_contact_force_pose
        self.contact_force_mags = self.net_tip_contact_force_mags
        self.obj_masses = self.obj_masses
        self.require_contact = self.cfg["env"]["require_contact"]
        self.require_n_bad_contacts = self.cfg["env"]["require_n_bad_contacts"]
        self.lambda_good_contact = self.cfg["env"]["lamda_good_contact"]
        self.lambda_bad_contact = self.cfg["env"]["lamda_bad_contact"]
        self.lambda_tip_obj_dist = self.cfg["env"]["lambda_tip_obj_dist"]
        self.lambda_contact_normal_penalty = self.cfg["env"]["lambda_contact_normal_penalty"]
        self.lambda_contact_normal_rew = self.cfg["env"]["lambda_contact_normal_rew"]
        self.lambda_tip_force_penalty = self.cfg["env"]["lambda_tip_force_penalty"]

        # Hand smoothness rewards
        self.actions = self.action_buf
        self.current_joint_pos = self.hand_joint_pos
        self.current_joint_vel = self.hand_joint_vel
        self.current_joint_eff = self.dof_force_tensor
        self.init_joint_pos = self._robot_limits["joint_pos"].default
        self.lambda_pose_penalty = self.cfg["env"]["lambda_pose_penalty"]
        self.lambda_torque_penalty = self.cfg["env"]["lambda_torque_penalty"]
        self.lambda_work_penalty = self.cfg["env"]["lambda_work_penalty"]
        self.lambda_linvel_penalty = self.cfg["env"]["lambda_linvel_penalty"]

        # Object smoothness
        self.obj_base_pos = self.obj_pos_centered
        self.centered_goal_pos = self.goal_pos_centered - self.pivot_point_pos_offset
        self.obj_linvel = self.obj_base_linvel
        self.current_pivot_axel = quat_rotate(self.obj_base_orn, self.pivot_axel_objframe)
        self.lambda_com_dist = self.cfg["env"]["lambda_com_dist"]
        self.lambda_axis_cos_dist = self.cfg["env"]["lambda_axis_cos_dist"]

        # Rotation reward
        self.obj_base_orn = self.obj_base_orn
        self.goal_base_orn = self.goal_base_orn
        self.prev_obj_orn = self.prev_obj_orn
        self.lambda_rot = self.cfg["env"]["lambda_rot"]
        self.rot_eps = self.cfg["env"]["rot_eps"]
        self.lambda_delta_rot = self.cfg["env"]["lambda_delta_rot"]
        self.delta_rot_clip_min = self.cfg["env"]["delta_rot_clip_min"]
        self.delta_rot_clip_max = self.cfg["env"]["delta_rot_clip_max"]

        # Keypoint reward
        self.lambda_kp = self.cfg["env"]["lambda_kp"]
        self.kp_lgsk_scale = self.cfg["env"]["kp_lgsk_scale"]
        self.kp_lgsk_eps = self.cfg["env"]["kp_lgsk_eps"]

        # Angular velocity reward
        self.obj_angvel = self.obj_base_angvel
        self.target_pivot_axel = self.pivot_axel_worldframe
        self.lambda_av = self.cfg["env"]["lambda_av"]
        self.av_clip_min = self.cfg["env"]["av_clip_min"]
        self.av_clip_max = self.cfg["env"]["av_clip_max"]
        self.lambda_av_penalty = self.cfg["env"]["lambda_av_penalty"]
        self.desired_max_av = self.cfg["env"]["desired_max_av"]
        self.desired_min_av = self.cfg["env"]["desired_min_av"]

    def compute_reward(self):
        """
        Calculate the reward and termination (including goal successes) per env.
        """

        # centered_obj_pos = self.obj_base_pos - self.obj_displacement_tensor
        # centered_goal_pos = self.goal_base_pos - self.goal_displacement_tensor

        fingertip_obj_pos = self.fingertip_pos - self.obj_base_pos.unsqueeze(1).repeat(1, self._dims.NumFingers.value, 1)
        finger_tip_obj_dist = torch.norm(fingertip_obj_pos, p=2, dim=-1)
                                         
        # centered_obj_kp_pos = self.obj_kp_positions - \
        #     self.obj_displacement_tensor.unsqueeze(0).unsqueeze(1).repeat(self.num_envs, self.n_keypoints, 1)
        centered_goal_pos = self.goal_pos_centered - self.pivot_point_pos_offset
        centered_goal_kp_pos = self.goal_kp_positions_centered - \
            self.pivot_point_pos_offset.unsqueeze(1).repeat(1, self.n_keypoints, 1)
        
        # success_tolerance = torch_rand_float(0.02, 0.03, (self.num_envs, 1), device=self.device).squeeze()

        # Penalty for contact normal
        # contact_normal_penalty = torch.abs(self.tip_contact_force_pose).sum(-1)
        # contact_normal_penalty = -torch.where(self.tip_object_contacts == 0, torch.pi, contact_normal_penalty).sum(-1)
        # print(torch.rad2deg(self.tip_contact_force_pose[0]))
       
        # reward for contact normal 
        # contact_normal_rew = torch.abs(self.tip_contact_force_pose).sum(-1)
        # contact_normal_rew = torch.where(self.tip_object_contacts == 0, 0.0, torch.pi - contact_normal_rew)
        # print(self.tip_contact_force_pose[0], contact_normal_rew[0])
        
        rotation_eval = self.eval_success_queue.mean()

        print_vars=False

        if self.total_steps%1000 == 0:
            print_vars=True
        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.reset_goal_buf[:],
            self.successes[:],
            self.consecutive_successes[:],
            self.rotation_counts[:],
            log_dict
        ) = compute_reward(
            # standard
            rew_buf=self.rew_buf,
            reset_buf=self.reset_buf,
            progress_buf=self.progress_buf,
            reset_goal_buf=self.reset_goal_buf,
            successes=self.successes,
            consecutive_successes=self.consecutive_successes,
            rotation_counts=self.rotation_counts,
            rotation_eval=rotation_eval,

            # Curricculum
            lambda_reward_curriculum=self.lambda_reward_curriculum,

            # termination and success criteria
            max_episode_length=self.cfg["env"]["episode_length"],
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            axis_deviat_reset_dist=self.cfg["env"]["axis_deviat_reset_dist"],
            success_tolerance=self.cfg["env"]["success_tolerance"],
            # success_tolerance=success_tolerance,
            av_factor=self.cfg["env"]["av_factor"],

            # success
            obj_kps=self.obj_kp_positions_centered,
            goal_kps=centered_goal_kp_pos,
            reach_goal_bonus=self.cfg["env"]["reach_goal_bonus"],
            early_reset_penalty=self.cfg["env"]["early_reset_penalty"],

            # precision grasping rew
            tip_object_contacts=self.tip_object_contacts,
            n_tip_contacts=self.n_tip_contacts,
            n_non_tip_contacts=self.n_non_tip_contacts,
            n_good_contacts=self.n_good_contacts,
            finger_tip_obj_dist = finger_tip_obj_dist,
            contact_pose=self.tip_contact_force_pose,
            contact_force_mags=self.net_tip_contact_force_mags,
            obj_masses=self.obj_masses,
            require_contact=self.cfg["env"]["require_contact"],
            require_n_bad_contacts = self.cfg["env"]["require_n_bad_contacts"],
            lamda_good_contact=self.cfg["env"]["lamda_good_contact"],
            lamda_bad_contact=self.cfg["env"]["lamda_bad_contact"],
            lambda_tip_obj_dist=self.cfg["env"]["lambda_tip_obj_dist"],
            lambda_contact_normal_penalty=self.cfg["env"]["lambda_contact_normal_penalty"],
            lambda_contact_normal_rew=self.cfg["env"]["lambda_contact_normal_rew"],
            lambda_tip_force_penalty=self.cfg["env"]["lambda_tip_force_penalty"],

            # hand smoothness rewards
            actions=self.action_buf,
            current_joint_pos=self.hand_joint_pos,
            current_joint_vel=self.hand_joint_vel,
            current_joint_eff=self.dof_force_tensor,
            init_joint_pos=self._robot_limits["joint_pos"].default,
            # init_joint_pos=self.init_dof_pos,
            lambda_pose_penalty=self.cfg["env"]["lambda_pose_penalty"],
            lambda_torque_penalty=self.cfg["env"]["lambda_torque_penalty"],
            lambda_work_penalty=self.cfg["env"]["lambda_work_penalty"],
            lambda_linvel_penalty=self.cfg["env"]["lambda_linvel_penalty"],

            # obj smoothness
            obj_base_pos=self.obj_pos_centered,
            goal_base_pos=centered_goal_pos,
            obj_linvel=self.obj_base_linvel,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
            lambda_com_dist=self.cfg["env"]["lambda_com_dist"],
            lambda_axis_cos_dist=self.cfg["env"]["lambda_axis_cos_dist"],

            # rot reward
            obj_base_orn=self.obj_base_orn,
            goal_base_orn=self.goal_base_orn,
            prev_obj_orn=self.prev_obj_orn,
            lambda_rot=self.cfg["env"]["lambda_rot"],
            rot_eps=self.cfg["env"]["rot_eps"],
            lambda_delta_rot = self.cfg["env"]["lambda_delta_rot"],
            delta_rot_clip_min = self.cfg["env"]["delta_rot_clip_min"],
            delta_rot_clip_max = self.cfg["env"]["delta_rot_clip_max"],

            # kp reward
            lambda_kp=self.cfg["env"]["lambda_kp"],
            kp_lgsk_scale=self.cfg["env"]["kp_lgsk_scale"],
            kp_lgsk_eps=self.cfg["env"]["kp_lgsk_eps"],

            # angvel reward
            obj_angvel=self.obj_base_angvel,
            target_pivot_axel=self.pivot_axel_worldframe,
            lambda_av=self.cfg["env"]["lambda_av"],
            av_clip_min=self.cfg["env"]["av_clip_min"],
            av_clip_max=self.cfg["env"]["av_clip_max"],
            lambda_av_penalty=self.cfg["env"]["lambda_av_penalty"],
            desired_max_av=self.cfg["env"]["desired_max_av"],
            desired_min_av=self.cfg["env"]["desired_min_av"],

            print_vars=print_vars,
        )

        self.extras.update({"metrics/"+k: v.mean() for k, v in log_dict.items()})
        self.extras.update({"metrics/rotation_eval": rotation_eval})
        self.extras.update({"metrics/lambda_reward_curriculum": self.lambda_reward_curriculum})
        self.extras.update({"metrics/lambda_gravity": self.lambda_gravity})

        #! Test code for incorporating the success bonus
        # success_bonus = self.reset_goal_buf * self.cfg["env"]["reach_goal_bonus"]
        # self.rew_buf += success_bonus


        # Accumulatte buffer
        self.accum_rew_buf += self.rew_buf

        if self.evaluate:
            # Only evaluate environments that last longer than 1 seconds
            finished_episode_mask = (self.reset_buf == 1) & (self.progress_buf > 20)
            self.stat_sum_rewards += self.accum_rew_buf[finished_episode_mask].sum()
            self.stat_sum_episode_length += self.progress_buf[finished_episode_mask].sum()
            self.stat_sum_rotation_counts += self.rotation_counts[finished_episode_mask].sum()
            self.stat_succeses += self.successes[finished_episode_mask].sum()
            self.env_evaluated += finished_episode_mask.sum()
            info = f'Eps evaluated {self.env_evaluated} | ' \
                f'avg reward: {self.stat_sum_rewards / self.env_evaluated:.2f} | ' \
                f'avg eps length: {self.stat_sum_episode_length / self.env_evaluated:.2f} | ' \
                f'avg rotation: {self.stat_sum_rotation_counts / self.env_evaluated:.2f} | ' \
                f'avg successes: {self.stat_succeses / self.env_evaluated:.4f} | '
            tprint(info)
            if self.env_evaluated >= self.max_evaluate_envs:
                exit()

    def visualise_features(self):

        super().visualise_features()

        for i in range(self.num_envs):

            # visualise pivot axel
            self.draw_axis(self.pivot_axel_p1[i], self.pivot_axel_worldframe[i], i, color=gymapi.Vec3(1.0, 1.0, 0.0))
            
            # visualise object frame pivot_axel
            obj_sym_axel_worldframe = quat_rotate(self.obj_base_orn, self.pivot_axel_objframe)
            self.draw_axis(self.pivot_axel_p1[i], obj_sym_axel_worldframe[i], i, color=gymapi.Vec3(0.0, 1.0, 1.0))

            # visualise angular velocity vector
            # obj_angvel_axel_worldframe = normalize(self.obj_base_angvel)
            # self.draw_axis(self.pivot_axel_p1[i], obj_angvel_axel_worldframe[i], i, color=gymapi.Vec3(1.0, 0.0, 1.0))

            # Debug: draw n lines in each env to visualise axel curriculum
            # n_lines = 1000
            # sample_pivot_axel_workframe = torch_random_dir_in_range(
            #         n_lines,
            #         range_moderator=self.rand_pivot_axel_limit,
            #         device=self.device
            # )

            # sample_pivot_axel_worldframe = quat_rotate(
            #     self.pivot_point_orn[i].unsqueeze(0).repeat((n_lines, 1)), 
            #     sample_pivot_axel_workframe
            # )

            # for j in range(n_lines):        
                
            #     rand_pivot_axel_p2_objframe = self.pivot_axel_p1 + sample_pivot_axel_worldframe[j] * self.pivot_line_scale

            #     rand_pivot_p2_objframe = gymapi.Vec3(
            #         rand_pivot_axel_p2_objframe[i, 0],
            #         rand_pivot_axel_p2_objframe[i, 1],
            #         rand_pivot_axel_p2_objframe[i, 2]
            #     )

            #     gymutil.draw_line(
            #         pivot_p1,
            #         rand_pivot_p2_objframe,
            #         gymapi.Vec3(1.0, 0.0, 1.0),
            #         self.gym,
            #         self.viewer,
            #         self.envs[i],
            #     )
