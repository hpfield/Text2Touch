"""
Train:
python gen_stable_grasps.py task=smg_grasp headless=True

# train low env num
python gen_stable_grasps.py task=smg_grasp task.env.num_envs=8 headless=False train.params.config.horizon_length=1024  train.params.config.minibatch_size=32

Test:
python gen_stable_grasps.py task=smg_grasp task.env.num_envs=8 test=True headless=False checkpoint=runs/smg_reorient/nn/smg_reorient.pth
"""
import os
import torch
import math
import numpy as np

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym import gymutil
from isaacgym.torch_utils import torch_rand_float, to_torch, normalize
from isaacgym.torch_utils import quat_mul
from isaacgym.torch_utils import quat_rotate
from isaacgym.torch_utils import quat_rotate_inverse
from isaacgym.torch_utils import quat_conjugate

from smg_gym.utils.torch_jit_utils import randomize_rotation
from smg_gym.utils.torch_jit_utils import torch_rand_noise
from smg_gym.tasks.rewards import compute_stable_grasp
from smg_gym.tasks.base_allegro import BaseAllegro


class AllegroGrasp(BaseAllegro):

    def __init__(
        self,
        cfg,
        sim_device,
        graphics_device_id,
        headless
    ):
        """
        Obs:
            joint_pos: 9
            joint_vel: 9
            joint_eff: 9
            fingertip_pos: 9
            fingertip_orn: 12
            latest_action: 9
            prev_action: 9
            bool_tip_contacts: 3
            tip_contact_forces: 9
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

        cfg["env"]["numObservations"] = self.calculate_buffer_size(cfg["enabled_obs"])

        if cfg["asymmetric_obs"]:
            cfg["env"]["numStates"] = self.calculate_buffer_size(cfg["enabled_states"])

        cfg["env"]["numActions"] = self._dims.ActionDim.value

        super(AllegroGrasp, self).__init__(
            cfg,
            sim_device,
            graphics_device_id,
            headless
        )
        
        # Some grasp params
        self.augment_epsilon = self.cfg["rand_params"]["augment_epsilon"]
        self.augment_noise = self.cfg["rand_params"]["augment_noise"]

        self.saved_grasping_states = torch.zeros(
            (0, self._dims.JointPositionDim.value + self._dims.PoseDim.value),
            dtype=torch.float,
            device=self.device
        )

        # Random axel force parameters
        self.apply_force_axes = to_torch(self.cfg["rand_params"]["rand_force_axis_list"], 
                                         dtype=torch.float, device=self.device)     
        self.force_apply_axis_idx = torch.zeros(size=(self.num_envs, ), device=self.device, dtype=torch.long)
        self.update_force_apply_axis_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def save_successful_grasps(self, env_ids_for_reset):

        # find stable grasps that lasted until the episode length
        success = self.progress_buf[env_ids_for_reset] == self.max_episode_length

        # Get object states in hand frame
        obj_pos = self.root_state_tensor[self.obj_indices, 0:3]
        obj_orn = self.root_state_tensor[self.obj_indices, 3:7]

        # Get obj in hand frame
        obj_pos_handframe = self.world_to_frame_pos(obj_pos, self.base_hand_pos, self.base_hand_orn)
        obj_orn_handframe = self.world_to_frame_orn(obj_orn, self.base_hand_orn)

        # concatenate joint positions and object positions
        all_states = torch.cat([
            self.dof_pos[:, :],
            obj_pos_handframe,
            obj_orn_handframe,
        ], dim=-1)

        # accumulate stable grasps
        self.saved_grasping_states = torch.cat([
            self.saved_grasping_states,
            all_states[env_ids_for_reset][success]
        ])

        # once cache has reached maximum size, save as numpy file
        print('Current cache size: {}'.format(self.saved_grasping_states.shape[0]))
        if len(self.saved_grasping_states) >= self.max_cached_grasp_size:
            if self.use_obj_urdf:
                grasp_filename = f'urdfs_{self.rand_obj_set_name}/{self.cached_grasp_name}_grasps_{self.obj_urdf}.npy'
            else:
                grasp_filename = f'{self.obj_name}_{self.rand_obj_set_name}/{self.cached_grasp_name}_grasps_r{str(round(self.obj_dim[0], 3)).replace(".", "")}w{str(round(self.obj_dim[1], 3)).replace(".", "")}.npy'

            print('Saving cache of stable grasps')
            save_file = os.path.join(
                os.path.dirname(__file__),
                '../../saved_grasps/allegro/',
                grasp_filename,
            )
            np.save(save_file, self.saved_grasping_states[:self.max_cached_grasp_size].cpu().numpy())
            exit()

    def _choose_env_obj_prop(self, ):

        # Define mass randmoization
        if self.randomize and self.rand_obj_mass:
            obj_mass = np.random.uniform(low=self._object_properties["object_mass"].rand_llim, 
                                     high=self._object_properties["object_mass"].rand_ulim)
        else:
            obj_mass = self._object_properties["object_mass"].default

        # Define center of mass randomization
        if self.randomize and self.rand_obj_com:
            obj_com = np.random.uniform(low=self._object_properties["object_com"].rand_llim,
                                        high=self._object_properties["object_com"].rand_ulim)
        else:
            obj_com = self._object_properties["object_com"].default

        # Define obj scale randomization to be smaller than actual defined size for more firm grasps during gaiting 
        obj_scale = self._object_properties["object_scale"].default * 0.9
        
        return obj_mass, obj_com, obj_scale

    def reset_hand(self, env_ids_for_reset):
        """
        Reset joint positions on hand, randomisation limits handled in init_joint_mins/maxs.
        """
        num_envs_to_reset = len(env_ids_for_reset)
        num_reset_sample_saved_grasps = math.floor(self.augment_epsilon * len(env_ids_for_reset))
        if self.cfg["env"]["use_cached_grasps"] and hasattr(self, 'sampled_pose_idx'):
            # randomly select from loaded grasps
            if (self.use_dim_list and self.rand_obj_dim) or (self.use_obj_urdf and self.rand_obj_urdf):
                obj_ids_for_reset = self.obj_ids[env_ids_for_reset]
                target_dof_pos = self.loaded_grasping_states[obj_ids_for_reset, self.sampled_pose_idx].clone()[:, :self._dims.JointPositionDim.value]
            else:
                target_dof_pos = self.loaded_grasping_states[self.sampled_pose_idx].clone()[:, :self._dims.JointPositionDim.value]
        else:
            # add randomisation to the joint poses
            if self.randomize and self.rand_hand_joints:

                # sample uniform random from max and min delta joint limits
                # rand_stddev = torch_rand_float(0.0, 1.0, (num_envs_to_reset, self.n_hand_dofs), device=self.device)

                # # add noise to DOF positions
                # delta_max = self._robot_limits["joint_pos"].rand_uplim - self._robot_limits["joint_pos"].default
                # delta_min = self._robot_limits["joint_pos"].rand_lolim - self._robot_limits["joint_pos"].default
                # target_dof_pos = self._robot_limits["joint_pos"].default + \
                #     delta_min + (delta_max - delta_min) * rand_stddev
                
                # Implementation from hora
                rand_stddev = torch_rand_float(-1.0, 1.0, (num_envs_to_reset, self.n_hand_dofs), device=self.device)
                target_dof_pos = self._robot_limits["joint_pos"].default + 0.25 * rand_stddev
                
                # Augment random hand dofs with saved grasp states + small noise
                if self.cfg["rand_params"]["augment"] and len(self.saved_grasping_states) > 0 and num_reset_sample_saved_grasps > 0: 
                    # Sample noise of mean 0 and std of 0.1
                    rand_noise_stddev = torch_rand_noise(self.augment_noise, (num_reset_sample_saved_grasps, self.n_hand_dofs), device=self.device)

                    # Sample saved grasp idx to add noise to
                    sample_saved_grasp_idx = np.random.randint(len(self.saved_grasping_states), size=num_reset_sample_saved_grasps)
                    augmented_dofs = self.saved_grasping_states[sample_saved_grasp_idx].clone()[:, :self._dims.JointPositionDim.value] + rand_noise_stddev
                    
                    sample_replace_dof_pos_idx = np.random.randint(num_envs_to_reset, size=num_reset_sample_saved_grasps)
                    target_dof_pos[sample_replace_dof_pos_idx] = augmented_dofs
            else:
                target_dof_pos = self._robot_limits["joint_pos"].default

        # print('hand_joint at env 0, ', target_dof_pos[0])

        # get default velocity and effort
        target_dof_vel = self._robot_limits["joint_vel"].default
        target_dof_eff = self._robot_limits["joint_eff"].default

        self.target_dof_pos[env_ids_for_reset, :self.n_hand_dofs] = target_dof_pos
        self.target_dof_vel[env_ids_for_reset, :self.n_hand_dofs] = target_dof_vel
        self.target_dof_eff[env_ids_for_reset, :self.n_hand_dofs] = target_dof_eff

        self.init_dof_pos[env_ids_for_reset, :self.n_hand_dofs] = target_dof_pos
        self.init_dof_vel[env_ids_for_reset, :self.n_hand_dofs] = target_dof_vel
        self.init_dof_eff[env_ids_for_reset, :self.n_hand_dofs] = target_dof_eff

        # reset robot fingertips state history
        for idx in range(1, self._state_history_len):
            self._hand_joint_pos_history[idx][env_ids_for_reset] = 0.0
            self._hand_joint_vel_history[idx][env_ids_for_reset] = 0.0

        # fill first sample from buffer to allow for deltas on next step
        self._hand_joint_pos_history[0][env_ids_for_reset, :] = target_dof_pos
        self._hand_joint_vel_history[0][env_ids_for_reset, :] = target_dof_vel

        # set DOF states to those reset
        hand_ids_int32 = self.hand_indices[env_ids_for_reset].to(torch.int32)

        # reset the targets for the sim pd_controller
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.target_dof_pos),
            gymtorch.unwrap_tensor(hand_ids_int32),
            num_envs_to_reset
        )
        self.gym.set_dof_velocity_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.target_dof_vel),
            gymtorch.unwrap_tensor(hand_ids_int32),
            num_envs_to_reset
        )
        self.gym.set_dof_actuation_force_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.target_dof_eff),
            gymtorch.unwrap_tensor(hand_ids_int32),
            num_envs_to_reset
        )

        # reset the state of the dofs
        self.dof_pos[env_ids_for_reset, :] = target_dof_pos
        self.dof_vel[env_ids_for_reset, :] = target_dof_vel
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(hand_ids_int32),
            num_envs_to_reset
        )

    def reset_target_pose(self, goal_env_ids_for_reset):
        """
        Reset target pose of the object.
        """
        rand_floats = torch_rand_float(
            -1.0, 1.0,
            (len(goal_env_ids_for_reset), 2),
            device=self.device
        )

        # full rand
        new_goal_quat = randomize_rotation(
            rand_floats[:, 0],
            rand_floats[:, 1],
            self.x_unit_tensor[goal_env_ids_for_reset],
            self.y_unit_tensor[goal_env_ids_for_reset]
        )

        self.root_state_tensor[self.goal_indices[goal_env_ids_for_reset], 3:7] = new_goal_quat
        self.reset_goal_buf[goal_env_ids_for_reset] = 0

    def reset_force_dir(self, env_ids_force_reset):
        '''
        reset applied force direction
        '''
        if self.rand_forces: 
            self.force_apply_axis_idx[env_ids_force_reset] = 0
            self.current_force_apply_axis[env_ids_force_reset] = self.apply_force_axes[self.force_apply_axis_idx[env_ids_force_reset]]

        else:
            # Only for dispplay purposes
            self.current_force_apply_axis[env_ids_force_reset] = normalize(self.gravity)

    def update_force_dir(self, env_ids_force_update):
        '''
        Update the applied force direction to the next one in the force apply axes list
        '''
        if self.rand_forces: 
            self.force_apply_axis_idx[env_ids_force_update] += 1
            self.force_apply_axis_idx = torch.where(self.force_apply_axis_idx  >= len(self.apply_force_axes), 
                                                    torch.zeros_like(self.force_apply_axis_idx), 
                                                    self.force_apply_axis_idx)
            self.current_force_apply_axis[env_ids_force_update] = self.apply_force_axes[self.force_apply_axis_idx[env_ids_force_update]]

            self.update_force_apply_axis_buf[env_ids_force_update] = 0

    def apply_forces(self):
        '''
        Apply randomisation forces to the object 
        '''

        # Apply forces to object as a scale of its mass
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


    def apply_resets(self):
        """
        Logic for applying resets
        """

        # If randomizing, apply on env resets
        if self.apply_dr:
            self.randomize_buf = self.domain_randomizer.apply_domain_randomization(
                randomize_buf=self.randomize_buf,
                reset_buf=self.reset_buf,
                sim_initialized=self.sim_initialized
            )

        env_ids_for_reset = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        goal_env_ids_for_reset = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)
        force_dir_env_ids_for_uodate = self.update_force_apply_axis_buf.nonzero(as_tuple=False).squeeze(-1)

        # don't save grasps if using cached grasps for reset
        if not self.cfg["env"]["use_cached_grasps"]:
            self.save_successful_grasps(env_ids_for_reset)
        # randomly select from loaded grasps
        else: 
            # randomly select from loaded grasps
            if self.cfg["env"]["use_cached_grasps"]:
                self.sampled_pose_idx = np.random.randint(self.max_cached_grasp_size, size=len(env_ids_for_reset))

        actor_root_state_reset_indices = []

        # nothing to reset
        if len(env_ids_for_reset) == 0 and len(goal_env_ids_for_reset) == 0 and len(force_dir_env_ids_for_uodate) == 0:
            return None

        # reset envs
        if len(env_ids_for_reset) > 0 or len(goal_env_ids_for_reset) > 0:
            self.reset_object(env_ids_for_reset)
            self.reset_hand(env_ids_for_reset)
            self.reset_force_dir(env_ids_for_reset)
            actor_root_state_reset_indices.append(self.obj_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.goal_indices[env_ids_for_reset])
            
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
            self.reset_buf[env_ids_for_reset] = 0
            self.successes[env_ids_for_reset] = 0
            self.applied_forces[env_ids_for_reset] = 0.0
            self.update_force_apply_axis_buf[env_ids_for_reset] = 0
            self.prev_net_tip_contact_forces[env_ids_for_reset] = 0.0

        # update applied force axis
        if len(force_dir_env_ids_for_uodate) > 0:
            self.update_force_dir(force_dir_env_ids_for_uodate)

    def fill_observation_buffer(self):
        """
        Fill observation buffer.
        shape = (num_envs, num_obs)
        """

        # fill obs buffer with observations shared across tasks.
        obs_cfg = self.cfg["enabled_obs"]
        start_offset, end_offset = self.standard_fill_buffer(self.obs_buf, obs_cfg)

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

        return self.priv_obs_buf
    
    def fill_history_obs_buffer(self):
        """
        Fill history obs buffer.
        shape = (num_envs, history_obs_len, num_history_obs)
        """
        # if states spec is empty then return
        if not self.cfg["history_obs"]:
            return
        
        current_obs_buf = torch.zeros((self.num_envs, self.history_obs_size[1]), device=self.device, dtype=torch.float)
        prev_obs_buf = self.history_obs_buf[:, 1:].clone()

        # fill obs buffer with observations shared across tasks.
        history_obs_cfg = self.cfg["enabled_history_obs"]
        start_offset, end_offset = self.standard_fill_buffer(current_obs_buf, history_obs_cfg)

        return self.history_obs_buf


    def compute_reward_and_termination(self):
        """
        Calculate the reward and termination (including goal successes) per env.
        """

        fingertip_obj_pos = self.fingertip_pos - self.obj_base_pos.unsqueeze(1).repeat(1, self._dims.NumFingers.value, 1)
        finger_tip_obj_dist = torch.norm(fingertip_obj_pos, p=2, dim=-1)

        # print((finger_tip_obj_dist > 0.055).any(-1))
        # print(finger_tip_obj_dist.sum(-1))

        centered_obj_pos = self.obj_base_pos - self.obj_displacement_tensor
        centered_goal_pos = self.goal_base_pos - self.goal_displacement_tensor

        # if any(self.tip_object_contacts[0]):
        #     print("Env 0 tip_contacted with n: ", self.tip_object_contacts[0])

        # if self.n_non_tip_contacts[0] > 0:
        #     print(" Env 0 Non tip_contacted with : ", self.n_non_tip_contacts[0])

        # print(" Env 0 is thumb tip in contact : ", self.thumb_tip_contacts[0])
        # print(" Env 0 is middle tip in contact : ", self.middle_tip_contacts[0])

        # print(['%.3f' % elem for elem in self.hand_joint_pos[8:12]])
        # print(self.hand_joint_pos)

        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.reset_goal_buf[:],
            self.update_force_apply_axis_buf[:],
            self.successes[:],
            self.consecutive_successes[:],
            log_dict
        ) = compute_stable_grasp(
            # standard
            rew_buf=self.rew_buf,
            reset_buf=self.reset_buf,
            progress_buf=self.progress_buf,
            reset_goal_buf=self.reset_goal_buf,
            update_force_axis_buf=self.update_force_apply_axis_buf,
            successes=self.successes,
            consecutive_successes=self.consecutive_successes,

            # termination and success criteria
            max_episode_length=self.cfg["env"]["episode_length"],
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            force_steps_per_axis=self.cfg["rand_params"]["force_steps_per_axis"],

            # stable grasp components
            thumb_tip_contacts=self.thumb_tip_contacts,
            middle_tip_contacts=self.middle_tip_contacts,
            n_tip_contacts=self.n_tip_contacts,
            n_non_tip_contacts=self.n_non_tip_contacts,
            finger_tip_obj_dist=finger_tip_obj_dist,
            net_tip_contact_force_mags=self.net_tip_contact_force_mags,
            obj_base_pos=centered_obj_pos,
            goal_base_pos=centered_goal_pos,
            obj_base_orn=self.obj_base_orn,
            init_obj_orn=self.init_obj_orn,
            current_joint_pos=self.hand_joint_pos,
            init_joint_pos=self._robot_limits["joint_pos"].default
        )

        # if self.reset_buf[0]:
        #     print("Env 0 resetted at step {}".format(self.progress_buf[0]))

        self.extras.update({"metrics/"+k: v.mean() for k, v in log_dict.items()})

