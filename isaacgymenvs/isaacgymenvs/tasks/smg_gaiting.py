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

from typing import Tuple, Dict

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym import gymutil

from isaacgym.torch_utils import to_torch
from isaacgym.torch_utils import quat_mul
from isaacgym.torch_utils import quat_rotate
from isaacgym.torch_utils import quat_rotate_inverse
from isaacgym.torch_utils import quat_from_angle_axis
from isaacgym.torch_utils import quat_conjugate
from isaacgym.torch_utils import torch_rand_float

from smg_gym.utils.torch_jit_utils import torch_random_dir
from smg_gym.utils.torch_jit_utils import torch_random_cardinal_dir
# from smg_gym.tasks.rewards import compute_reward
from smg_gym.tasks.base_hand import BaseShadowModularGrasper

from smg_gym.utils.torch_jit_utils import lgsk_kernel


class SMGGaiting(BaseShadowModularGrasper):

    def __init__(
        self,
        cfg,
        rl_device,
        sim_device,
        graphics_device_id,
        headless,
        virtual_screen_capture,
        force_render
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

        cfg["initArgs"] = {}
        cfg["initArgs"]["rlDevice"] = rl_device
        cfg["initArgs"]["virtualScreenCapture"] = virtual_screen_capture
        cfg["initArgs"]["forceRender"] = force_render

        # target vars
        self.rotate_increment_degrees = cfg["env"]["rotateIncrementDegrees"]
        default_pivot_axel = np.array(cfg["env"]["default_pivot_axel"])
        self.default_pivot_axel = default_pivot_axel/np.linalg.norm(default_pivot_axel)

        # termination vars
        self.max_episode_length = cfg["env"]["episode_length"]

        # task specific randomisation params
        self.rand_pivot_pos = cfg["rand_params"]["rand_pivot_pos"]
        self.rand_pivot_axel = cfg["rand_params"]["rand_pivot_axel"]

        super(SMGGaiting, self).__init__(
            cfg,
            sim_device,
            graphics_device_id,
            headless
        )

        num_envs = cfg["env"]["numEnvs"]
        self.train_progress_buf = torch.zeros(size=(num_envs, ), device=self.device)

        self._setup_pivot_point()

    def _setup_pivot_point(self):

        # fixed vars
        self.pivot_line_scale = 0.2
        self.pivot_axel_p1 = to_torch(self.default_goal_pos, dtype=torch.float,
                                      device=self.device).repeat((self.num_envs, 1))

        # vars that change on reset (with randomisation)
        self.pivot_point_pos_offset = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_point_pos = torch.zeros(size=(self.num_envs, 3), device=self.device)

        self.pivot_axel_worldframe = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_axel_workframe = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.pivot_axel_objframe = torch.zeros(size=(self.num_envs, 3), device=self.device)

        # get indices of pivot points
        self.pivot_point_body_idxs = self._get_pivot_point_idxs(self.envs[0], self.hand_actor_handles[0])

        # amount by which to rotate
        self.rotate_increment = torch.ones(size=(self.num_envs, ), device=self.device) * \
            self.rotate_increment_degrees * np.pi / 180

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
        pivot_states = self.rigid_body_tensor[env_ids_for_reset, self.pivot_point_body_idxs, :]
        pivot_point_pos = pivot_states[..., 0:3]
        pivot_point_orn = pivot_states[..., 3:7]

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

        # set the default axel direction
        self.pivot_axel_workframe[env_ids_for_reset, :] = to_torch(
            self.default_pivot_axel,
            dtype=torch.float,
            device=self.device
        ).repeat((num_envs_to_reset, 1))

        # randomise direction of pivot axel
        if self.randomize:
            if self.rand_pivot_axel == 'full_rand':
                self.pivot_axel_workframe[env_ids_for_reset, :] = torch_random_dir(
                    num_envs_to_reset,
                    device=self.device
                )
            elif self.rand_pivot_axel == 'cardinal':
                self.pivot_axel_workframe[env_ids_for_reset, :] = torch_random_cardinal_dir(
                    num_envs_to_reset,
                    device=self.device
                )

        self.pivot_axel_worldframe[env_ids_for_reset, :] = quat_rotate(
            pivot_point_orn, self.pivot_axel_workframe[env_ids_for_reset, :])

        # find the same pivot axel in the object frame
        obj_base_orn = self.root_state_tensor[self.obj_indices, 3:7]
        self.pivot_axel_objframe[env_ids_for_reset] = quat_rotate_inverse(
            obj_base_orn[env_ids_for_reset], self.pivot_axel_worldframe[env_ids_for_reset, :])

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
        rotate_quat = quat_from_angle_axis(self.rotate_increment, self.pivot_axel_objframe)

        self.root_state_tensor[
            self.goal_indices[goal_env_ids_for_reset], 3:7
        ] = quat_mul(self.goal_base_orn, rotate_quat)[goal_env_ids_for_reset, :]
        self.reset_goal_buf[goal_env_ids_for_reset] = 0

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

        actor_root_state_reset_indices = []

        # nothing to reset
        if len(env_ids_for_reset) == 0 and len(goal_env_ids_for_reset) == 0:
            return None

        # reset envs
        if len(env_ids_for_reset) > 0:
            self.reset_object(env_ids_for_reset)
            self.reset_hand(env_ids_for_reset)
            self.reset_target_pose(env_ids_for_reset)
            self.reset_target_axis(env_ids_for_reset)
            self.rotate_target_pose(env_ids_for_reset)
            actor_root_state_reset_indices.append(self.obj_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.goal_indices[env_ids_for_reset])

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
        self.reset_buf[env_ids_for_reset] = 0
        self.successes[env_ids_for_reset] = 0

    def fill_observation_buffer(self):
        """
        Fill observation buffer.
        shape = (num_envs, num_obs)
        """

        # fill obs buffer with observations shared across tasks.
        obs_cfg = self.cfg["enabled_obs"]
        start_offset, end_offset = self.standard_fill_buffer(self.obs_buf, obs_cfg)

        # target pivot axel vec
        if obs_cfg["pivot_axel_vec"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.VecDim.value
            self.obs_buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # target pivot axel pos
        if obs_cfg["pivot_axel_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            self.obs_buf[:, start_offset:end_offset] = self.pivot_point_pos_offset

        return self.obs_buf
    
    def compute_observations(self):

        # get which tips are in contact
        if self.contact_sensor_modality == 'rich_cpu':
            self.get_rich_fingertip_contacts()

        (self.net_tip_contact_forces,
         self.tip_object_contacts,
         self.n_tip_contacts,
         self.n_non_tip_contacts) = self.get_fingertip_contacts()

        # get tcp positions
        fingertip_states = self.rigid_body_tensor[:, self.fingertip_tcp_body_idxs, :]
        self.fingertip_pos = fingertip_states[..., 0:3].reshape(self.num_envs, self._dims.FingertipPosDim.value)
        self.fingertip_orn = self.canonicalise_quat(fingertip_states[..., 3:7])
        self.fingertip_linvel = fingertip_states[..., 7:10]
        self.fingertip_angvel = fingertip_states[..., 10:13]

        # get hand joint pos and vel
        self.hand_joint_pos = self.dof_pos[:, :].squeeze()
        self.hand_joint_vel = self.dof_vel[:, :].squeeze()

        # use position deltas instead of velocity tensor
        # self.hand_joint_vel = self._hand_joint_pos_history[0] - self._hand_joint_pos_history[1]
        # self.hand_joint_acc = self._hand_joint_vel_history[0] - self._hand_joint_vel_history[1]

        # get object pose / vel
        self.obj_base_pos = self.root_state_tensor[self.obj_indices, 0:3]
        self.obj_base_orn = self.canonicalise_quat(self.root_state_tensor[self.obj_indices, 3:7])
        self.obj_base_linvel = self.root_state_tensor[self.obj_indices, 7:10]
        self.obj_base_angvel = self.root_state_tensor[self.obj_indices, 10:13]

        # get goal pose
        self.goal_base_pos = self.root_state_tensor[self.goal_indices, 0:3]
        self.goal_base_orn = self.canonicalise_quat(self.root_state_tensor[self.goal_indices, 3:7])

        # relative goal pose w.r.t. obj pose
        self.active_quat = self.canonicalise_quat(quat_mul(self.obj_base_orn, quat_conjugate(self.goal_base_orn)))

        # update the current keypoint positions
        for i in range(self.n_keypoints):
            self.obj_kp_positions[:, i, :] = self.obj_base_pos + \
                quat_rotate(self.obj_base_orn, self.kp_basis_vecs[i].repeat(self.num_envs, 1) * self.kp_dist)
            self.goal_kp_positions[:, i, :] = self.goal_base_pos + \
                quat_rotate(self.goal_base_orn, self.kp_basis_vecs[i].repeat(self.num_envs, 1) * self.kp_dist)
            
        self.initial_robot_position = self._robot_limits["joint_pos"].default ##
        self.target_axis = self.pivot_axel_worldframe ##
        self.object_rotation_axis = self.pivot_axel_objframe ##

        self.centered_obj_pos = self.obj_base_pos - self.obj_displacement_tensor ##
        self.centered_goal_pos = self.goal_base_pos - self.goal_displacement_tensor ##

        self.centered_obj_kp_pos = self.obj_kp_positions - \
            self.obj_displacement_tensor.unsqueeze(0).unsqueeze(1).repeat(self.num_envs, self.n_keypoints, 1) ##
        self.centered_goal_kp_pos = self.goal_kp_positions - \
            self.goal_displacement_tensor.unsqueeze(0).unsqueeze(1).repeat(self.num_envs, self.n_keypoints, 1) - \
            self.pivot_point_pos_offset.unsqueeze(1).repeat(1, self.n_keypoints, 1) ##
        
        self.train_progress_buf += 1

        # append observations to history stack
        self._hand_joint_pos_history.appendleft(self.hand_joint_pos.clone())
        self._hand_joint_vel_history.appendleft(self.hand_joint_vel.clone())
        self._object_base_pos_history.appendleft(self.obj_base_pos.clone())
        self._object_base_orn_history.appendleft(self.obj_base_orn.clone())

    def align_variables(self):
        # Setup additional variables for config settings #! This is to enable use of human reward as context
        # Define variables to match the compute_successes function signature
        self.obj_base_pos = self.centered_obj_pos
        self.goal_base_pos = self.centered_goal_pos
        self.obj_linvel = self.obj_base_linvel
        self.obj_orn = self.obj_base_orn
        self.goal_orn = self.goal_base_orn
        self.obj_angvel = self.obj_base_angvel
        self.current_pivot_axel = quat_rotate(self.obj_base_orn, self.pivot_axel_objframe)
        self.target_pivot_axel = self.pivot_axel_worldframe
        self.obj_kps=self.centered_obj_kp_pos
        self.goal_kps=self.centered_goal_kp_pos
        self.actions=self.action_buf
        self.current_joint_pos=self.hand_joint_pos
        self.current_joint_vel=self.hand_joint_vel,
        self.current_joint_eff=self.dof_force_tensor,

        # Configuration variables
        self.max_episode_length = self.cfg["env"]["episode_length"]
        self.fall_reset_dist = self.cfg["env"]["fall_reset_dist"]
        self.success_tolerance = self.cfg["env"]["success_tolerance"]
        self.av_factor = self.cfg["env"]["av_factor"]
        self.reach_goal_bonus = self.cfg["env"]["reach_goal_bonus"]
        self.drop_obj_penalty = self.cfg["env"]["drop_obj_penalty"]
        self.require_contact = self.cfg["env"]["require_contact"]
        self.lamda_good_contact = self.cfg["env"]["lamda_good_contact"]
        self.lamda_bad_contact = self.cfg["env"]["lamda_bad_contact"]
        self.lambda_pose_penalty = self.cfg["env"]["lambda_pose_penalty"]
        self.lambda_torque_penalty = self.cfg["env"]["lambda_torque_penalty"]
        self.lambda_work_penalty = self.cfg["env"]["lambda_work_penalty"]
        self.lambda_linvel_penalty = self.cfg["env"]["lambda_linvel_penalty"]
        self.lambda_com_dist = self.cfg["env"]["lambda_com_dist"]
        self.lambda_axis_cos_dist = self.cfg["env"]["lambda_axis_cos_dist"]
        self.lambda_rot = self.cfg["env"]["lambda_rot"]
        self.rot_eps = self.cfg["env"]["rot_eps"]
        self.lambda_kp = self.cfg["env"]["lambda_kp"]
        self.kp_lgsk_scale = self.cfg["env"]["kp_lgsk_scale"]
        self.kp_lgsk_eps = self.cfg["env"]["kp_lgsk_eps"]
        self.lambda_av = self.cfg["env"]["lambda_av"]
        self.av_clip_min = self.cfg["env"]["av_clip_min"]
        self.av_clip_max = self.cfg["env"]["av_clip_max"]
        self.init_joint_pos=self._robot_limits["joint_pos"].default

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

        return self.states_buf

    def compute_reward(self):
        """
        Calculate the reward and termination (including goal successes) per env.
        """

        # (
        #     self.rew_buf[:],
        #     self.reset_buf[:],
        #     self.reset_goal_buf[:],
        #     self.successes[:],
        #     self.consecutive_successes[:],
        #     log_dict
        # ) = compute_smg_gaiting_reward(
        #     # standard
        #     rew_buf=self.rew_buf,
        #     reset_buf=self.reset_buf,
        #     progress_buf=self.progress_buf,
        #     reset_goal_buf=self.reset_goal_buf,
        #     successes=self.successes,
        #     consecutive_successes=self.consecutive_successes,

        #     # termination and success criteria
        #     max_episode_length=self.cfg["env"]["episode_length"],
        #     fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
        #     success_tolerance=self.cfg["env"]["success_tolerance"],
        #     av_factor=self.cfg["env"]["av_factor"],

        #     # success
        #     obj_kps=self.centered_obj_kp_pos,
        #     goal_kps=self.centered_goal_kp_pos,
        #     reach_goal_bonus=self.cfg["env"]["reach_goal_bonus"],
        #     drop_obj_penalty=self.cfg["env"]["drop_obj_penalty"],

        #     # precision grasping rew
        #     n_tip_contacts=self.n_tip_contacts,
        #     n_non_tip_contacts=self.n_non_tip_contacts,
        #     require_contact=self.cfg["env"]["require_contact"],
        #     lamda_good_contact=self.cfg["env"]["lamda_good_contact"],
        #     lamda_bad_contact=self.cfg["env"]["lamda_bad_contact"],

        #     # hand smoothness rewards
        #     actions=self.action_buf,
        #     current_joint_pos=self.hand_joint_pos,
        #     current_joint_vel=self.hand_joint_vel,
        #     current_joint_eff=self.dof_force_tensor,
        #     init_joint_pos=self._robot_limits["joint_pos"].default,
        #     lambda_pose_penalty=self.cfg["env"]["lambda_pose_penalty"],
        #     lambda_torque_penalty=self.cfg["env"]["lambda_torque_penalty"],
        #     lambda_work_penalty=self.cfg["env"]["lambda_work_penalty"],
        #     lambda_linvel_penalty=self.cfg["env"]["lambda_linvel_penalty"],

        #     # obj smoothness
        #     obj_base_pos=self.centered_obj_pos,
        #     goal_base_pos=self.centered_goal_pos,
        #     obj_linvel=self.obj_base_linvel,
        #     current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
        #     lambda_com_dist=self.cfg["env"]["lambda_com_dist"],
        #     lambda_axis_cos_dist=self.cfg["env"]["lambda_axis_cos_dist"],

        #     # rot reward
        #     obj_base_orn=self.obj_base_orn,
        #     goal_base_orn=self.goal_base_orn,
        #     lambda_rot=self.cfg["env"]["lambda_rot"],
        #     rot_eps=self.cfg["env"]["rot_eps"],

        #     # kp reward
        #     lambda_kp=self.cfg["env"]["lambda_kp"],
        #     kp_lgsk_scale=self.cfg["env"]["kp_lgsk_scale"],
        #     kp_lgsk_eps=self.cfg["env"]["kp_lgsk_eps"],

        #     # angvel reward
        #     obj_angvel=self.obj_base_angvel,
        #     target_pivot_axel=self.pivot_axel_worldframe,
        #     lambda_av=self.cfg["env"]["lambda_av"],
        #     av_clip_min=self.cfg["env"]["av_clip_min"],
        #     av_clip_max=self.cfg["env"]["av_clip_max"],
        # )
        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.reset_goal_buf[:],
            self.successes[:],
            self.consecutive_successes[:],
            log_dict
        ) = compute_smg_gaiting_reward(
            # standard
            rew_buf=self.rew_buf,
            reset_buf=self.reset_buf,
            progress_buf=self.progress_buf,
            reset_goal_buf=self.reset_goal_buf,
            successes=self.successes,
            consecutive_successes=self.consecutive_successes,

            # success
            obj_kps=self.centered_obj_kp_pos,
            goal_kps=self.centered_goal_kp_pos,

            # precision grasping rewards
            n_tip_contacts=self.n_tip_contacts,
            n_non_tip_contacts=self.n_non_tip_contacts,

            # hand smoothness rewards
            actions=self.action_buf,
            current_joint_pos=self.hand_joint_pos,
            current_joint_vel=self.hand_joint_vel,
            current_joint_eff=self.dof_force_tensor,
            init_joint_pos=self._robot_limits["joint_pos"].default,

            # obj smoothness
            obj_base_pos=self.centered_obj_pos,
            goal_base_pos=self.centered_goal_pos,
            obj_linvel=self.obj_base_linvel,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),

            # rot reward
            obj_base_orn=self.obj_base_orn,
            goal_base_orn=self.goal_base_orn,

            # kp reward
            obj_angvel=self.obj_base_angvel,
            target_pivot_axel=self.pivot_axel_worldframe
        )



        self.extras.update({"metrics/"+k: v.mean() for k, v in log_dict.items()})

    def visualise_features(self):

        super().visualise_features()

        for i in range(self.num_envs):

            # visualise pivot axel
            pivot_p1 = gymapi.Vec3(
                self.pivot_axel_p1[i, 0],
                self.pivot_axel_p1[i, 1],
                self.pivot_axel_p1[i, 2]
            )

            pivot_axel_p2_worldframe = self.pivot_axel_p1 + self.pivot_axel_worldframe * self.pivot_line_scale
            pivot_p2 = gymapi.Vec3(
                pivot_axel_p2_worldframe[i, 0],
                pivot_axel_p2_worldframe[i, 1],
                pivot_axel_p2_worldframe[i, 2]
            )

            gymutil.draw_line(
                pivot_p1,
                pivot_p2,
                gymapi.Vec3(1.0, 1.0, 0.0),
                self.gym,
                self.viewer,
                self.envs[i],
            )

            # visualise object frame pivot_axel
            current_obj_pivot_axel_worldframe = quat_rotate(self.obj_base_orn, self.pivot_axel_objframe)
            pivot_axel_p2_objframe = self.pivot_axel_p1 + current_obj_pivot_axel_worldframe * self.pivot_line_scale

            pivot_p2_objframe = gymapi.Vec3(
                pivot_axel_p2_objframe[i, 0],
                pivot_axel_p2_objframe[i, 1],
                pivot_axel_p2_objframe[i, 2]
            )

            gymutil.draw_line(
                pivot_p1,
                pivot_p2_objframe,
                gymapi.Vec3(0.0, 1.0, 1.0),
                self.gym,
                self.viewer,
                self.envs[i],
            )



@torch.jit.script
def compute_smg_gaiting_reward(
    # standard
    rew_buf: torch.Tensor,
    reset_buf: torch.Tensor,
    progress_buf: torch.Tensor,
    reset_goal_buf: torch.Tensor,
    successes: torch.Tensor,
    consecutive_successes: torch.Tensor,

    # success
    obj_kps: torch.Tensor,
    goal_kps: torch.Tensor,
    n_tip_contacts: torch.Tensor,
    n_non_tip_contacts: torch.Tensor,
    actions: torch.Tensor,
    current_joint_pos: torch.Tensor,
    current_joint_vel: torch.Tensor,
    current_joint_eff: torch.Tensor,
    init_joint_pos: torch.Tensor,
    obj_base_pos: torch.Tensor,
    goal_base_pos: torch.Tensor,
    obj_linvel: torch.Tensor,
    current_pivot_axel: torch.Tensor,
    obj_base_orn: torch.Tensor,
    goal_base_orn: torch.Tensor,
    obj_angvel: torch.Tensor,
    target_pivot_axel: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:

    # Define local variables here
    max_episode_length = 200
    fall_reset_dist = 0.05
    success_tolerance = 0.015
    av_factor = 0.01
    reach_goal_bonus = 10.0
    lamda_bad_contact = 0.3
    lambda_pose_penalty = 0.2
    lambda_kp = 1.0
    kp_lgsk_scale = 50.0
    kp_lgsk_eps = 2.0
    av_clip_min = -0.5
    av_clip_max = 0.5

    # ROTATION REWARD
    quat_diff = quat_mul(obj_base_orn, quat_conjugate(goal_base_orn))
    rot_dist = 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))
    rot_rew = (1.0 / (torch.abs(rot_dist)))

    # KEYPOINT REWARD
    kp_deltas = torch.norm(obj_kps - goal_kps, p=2, dim=-1)
    mean_kp_dist = kp_deltas.mean(dim=-1)
    kp_rew = lgsk_kernel(kp_deltas, scale=kp_lgsk_scale, eps=kp_lgsk_eps).mean(dim=-1)

    # ANGVEL REWARD
    obj_angvel_about_axis = torch.sum(obj_angvel * target_pivot_axel, dim=1)
    av_rew = torch.clamp(obj_angvel_about_axis, min=av_clip_min, max=av_clip_max)

    # HAND SMOOTHNESS
    hand_pose_penalty = -torch.norm(current_joint_pos - init_joint_pos, p=2, dim=-1)
    torque_penalty = -torch.norm(current_joint_eff, p=2, dim=-1)
    work_penalty = -torch.sum(torch.abs(current_joint_eff * current_joint_vel), dim=-1)

    # OBJECT SMOOTHNESS
    com_dist_rew = -torch.norm(obj_base_pos - goal_base_pos, p=2, dim=-1)
    obj_linvel_penalty = -torch.norm(obj_linvel, p=2, dim=-1)
    axis_cos_dist = -(1.0 - torch.nn.functional.cosine_similarity(target_pivot_axel, current_pivot_axel, dim=1, eps=1e-12))

    # Total reward
    total_reward = \
        lambda_kp * kp_rew + \
        lambda_pose_penalty * hand_pose_penalty

    # PRECISION GRASP
    total_reward = torch.where(n_non_tip_contacts > 0, total_reward - lamda_bad_contact, total_reward)
    total_reward = torch.where(mean_kp_dist <= success_tolerance, total_reward + reach_goal_bonus, total_reward)
    total_reward = torch.where(mean_kp_dist >= fall_reset_dist, total_reward, total_reward)

    goal_resets = torch.where(mean_kp_dist <= success_tolerance, torch.ones_like(reset_goal_buf), reset_goal_buf)
    successes = successes + goal_resets

    resets = torch.zeros_like(reset_buf)
    resets = torch.where(mean_kp_dist >= fall_reset_dist, torch.ones_like(reset_buf), resets)
    resets = torch.where(progress_buf >= max_episode_length, torch.ones_like(resets), resets)

    num_resets = torch.sum(resets)
    finished_cons_successes = torch.sum(successes * resets.float())
    cons_successes = torch.where(
        num_resets > 0,
        av_factor * finished_cons_successes / num_resets + (1.0 - av_factor) * consecutive_successes,
        consecutive_successes,
    )

    info: Dict[str, torch.Tensor] = {
        'successes': successes,
        'successes_cons': cons_successes,
        'num_tip_contacts': n_tip_contacts,
        'num_non_tip_contacts': n_non_tip_contacts,
        'reward_rot': rot_rew,
        'reward_keypoint': kp_rew,
        'reward_angvel': av_rew,
        'reward_total': total_reward,
        'penalty_hand_pose': hand_pose_penalty,
        'penalty_hand_torque': torque_penalty,
        'penalty_hand_work': work_penalty,
        'reward_com_dist': com_dist_rew,
        'penalty_obj_linvel': obj_linvel_penalty,
        'penalty_axis_cos_dist': axis_cos_dist,
    }

    return total_reward, resets, goal_resets, successes, cons_successes, info




# @torch.jit.script
# def compute_smg_gaiting_reward(
#     # standard
#     rew_buf: torch.Tensor,
#     reset_buf: torch.Tensor,
#     progress_buf: torch.Tensor,
#     reset_goal_buf: torch.Tensor,
#     successes: torch.Tensor,
#     consecutive_successes: torch.Tensor,

#     # termination and success criteria
#     max_episode_length: float,
#     fall_reset_dist: float,
#     success_tolerance: float,
#     av_factor: float,

#     # success
#     obj_kps: torch.Tensor,
#     goal_kps: torch.Tensor,
#     reach_goal_bonus: float,
#     drop_obj_penalty: float,

#     # precision grasping rew
#     n_tip_contacts: torch.Tensor,
#     n_non_tip_contacts: torch.Tensor,
#     require_contact: bool,
#     lamda_good_contact: float,
#     lamda_bad_contact: float,

#     # hand smoothness rewards
#     actions: torch.Tensor,
#     current_joint_pos: torch.Tensor,
#     current_joint_vel: torch.Tensor,
#     current_joint_eff: torch.Tensor,
#     init_joint_pos: torch.Tensor,
#     lambda_pose_penalty: float,
#     lambda_torque_penalty: float,
#     lambda_work_penalty: float,
#     lambda_linvel_penalty: float,

#     # obj smoothness reward
#     obj_base_pos: torch.Tensor,
#     goal_base_pos: torch.Tensor,
#     obj_linvel: torch.Tensor,
#     current_pivot_axel: torch.Tensor,
#     lambda_com_dist: float,
#     lambda_axis_cos_dist: float,

#     # hybrid reward
#     obj_base_orn: torch.Tensor,
#     goal_base_orn: torch.Tensor,
#     lambda_rot: float,
#     rot_eps: float,

#     # kp reward
#     lambda_kp: float,
#     kp_lgsk_scale: float,
#     kp_lgsk_eps: float,

#     # angvel reward
#     obj_angvel: torch.Tensor,
#     target_pivot_axel: torch.Tensor,
#     lambda_av: float,
#     av_clip_min: float,
#     av_clip_max: float,

# ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:

#     # ROTATION REWARD
#     # cosine distance between obj and goal orientation
#     quat_diff = quat_mul(obj_base_orn, quat_conjugate(goal_base_orn))
#     rot_dist = 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))
#     rot_rew = (1.0 / (torch.abs(rot_dist) + rot_eps))

#     # KEYPOINT REWARD
#     # distance between obj and goal keypoints
#     kp_deltas = torch.norm(obj_kps - goal_kps, p=2, dim=-1)
#     mean_kp_dist = kp_deltas.mean(dim=-1)
#     kp_rew = lgsk_kernel(kp_deltas, scale=kp_lgsk_scale, eps=kp_lgsk_eps).mean(dim=-1)

#     # ANGVEL REWARD
#     # bound and scale rewards such that they are in similar ranges
#     obj_angvel_about_axis = torch.sum(obj_angvel * target_pivot_axel, dim=1)
#     av_rew = torch.clamp(obj_angvel_about_axis, min=av_clip_min, max=av_clip_max)

#     # HAND SMOOTHNESS
#     # Penalty for deviating from the original grasp pose by too much
#     hand_pose_penalty = -torch.norm(current_joint_pos - init_joint_pos, p=2, dim=-1)
#     # Penalty for high torque
#     torque_penalty = -torch.norm(current_joint_eff, p=2, dim=-1)
#     # Penalty for high work
#     work_penalty = -torch.sum(torch.abs(current_joint_eff * current_joint_vel), dim=-1)

#     # OBJECT SMOOTHNESS
#     # distance between obj and goal COM
#     com_dist_rew = -torch.norm(obj_base_pos - goal_base_pos, p=2, dim=-1)
#     # Penalty for object linear velocity
#     obj_linvel_penalty = -torch.norm(obj_linvel, p=2, dim=-1)
#     # Penalty for axis deviation
#     axis_cos_dist = -(1.0 - torch.nn.functional.cosine_similarity(target_pivot_axel, current_pivot_axel, dim=1, eps=1e-12))

#     # Total reward is: position distance + orientation alignment + action regularization + success bonus + fall penalty
#     total_reward = \
#         lambda_rot * rot_rew + \
#         lambda_kp * kp_rew + \
#         lambda_av * av_rew + \
#         lambda_pose_penalty * hand_pose_penalty + \
#         lambda_torque_penalty * torque_penalty + \
#         lambda_work_penalty * work_penalty + \
#         lambda_com_dist * com_dist_rew + \
#         lambda_linvel_penalty * obj_linvel_penalty + \
#         lambda_axis_cos_dist * axis_cos_dist


#     # PRECISION GRASP
#     # add reward for contacting with tips
#     total_reward = torch.where(n_tip_contacts >= 2, total_reward + lamda_good_contact, total_reward)

#     # add penalty for contacting with links other than the tips
#     total_reward = torch.where(n_non_tip_contacts > 0, total_reward - lamda_bad_contact, total_reward)

#     # Success bonus: orientation is within `success_tolerance` of goal orientation
#     total_reward = torch.where(mean_kp_dist <= success_tolerance, total_reward + reach_goal_bonus, total_reward)

#     # Fall penalty: distance to the goal is larger than a threashold
#     total_reward = torch.where(mean_kp_dist >= fall_reset_dist, total_reward - drop_obj_penalty, total_reward)

#     # zero reward when less than 2 tips in contact
#     if require_contact:
#         total_reward = torch.where(n_tip_contacts < 2, torch.zeros_like(rew_buf), total_reward)

#     # Find out which envs hit the goal and update successes count
#     goal_resets = torch.where(mean_kp_dist <= success_tolerance, torch.ones_like(reset_goal_buf), reset_goal_buf)
#     successes = successes + goal_resets

#     # Check env termination conditions, including maximum success number
#     resets = torch.zeros_like(reset_buf)
#     resets = torch.where(mean_kp_dist >= fall_reset_dist, torch.ones_like(reset_buf), resets)
#     resets = torch.where(progress_buf >= max_episode_length, torch.ones_like(resets), resets)

#     # find average consecutive successes
#     num_resets = torch.sum(resets)
#     finished_cons_successes = torch.sum(successes * resets.float())
#     cons_successes = torch.where(
#         num_resets > 0,
#         av_factor * finished_cons_successes / num_resets + (1.0 - av_factor) * consecutive_successes,
#         consecutive_successes,
#     )

#     info: Dict[str, torch.Tensor] = {

#         'successes': successes,
#         'successes_cons': cons_successes,

#         'num_tip_contacts': n_tip_contacts,
#         'num_non_tip_contacts': n_non_tip_contacts,

#         'reward_rot': rot_rew,
#         'reward_keypoint': kp_rew,
#         'reward_angvel': av_rew,
#         'reward_total': total_reward,

#         'penalty_hand_pose': hand_pose_penalty,
#         'penalty_hand_torque': torque_penalty,
#         'penalty_hand_work': work_penalty,

#         'reward_com_dist': com_dist_rew,
#         'penalty_obj_linvel': obj_linvel_penalty,
#         'penalty_axis_cos_dist': axis_cos_dist,
#     }

#     return total_reward, resets, goal_resets, successes, cons_successes, info
