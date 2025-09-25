from typing import Deque
import os
import numpy as np
import torch
from collections import deque
import cv2
import random

from isaacgym.torch_utils import quat_mul
from isaacgym.torch_utils import quat_conjugate
from isaacgym.torch_utils import quat_rotate, quat_rotate_inverse, quat_from_euler_xyz
from isaacgym.torch_utils import to_torch
from isaacgym.torch_utils import torch_rand_float
from isaacgym.torch_utils import quat_unit
from isaacgym.torch_utils import get_axis_params
from isaacgym.torch_utils import normalize
from isaacgym.torch_utils import scale
from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym import gymutil


from smg_gym.tasks.base_vec_task import VecTask
from smg_gym.utils.torch_jit_utils import randomize_rotation
from smg_gym.utils.torch_jit_utils import saturate
from smg_gym.utils.torch_jit_utils import scale_transform
from smg_gym.utils.torch_jit_utils import scale_new_range
from smg_gym.utils.torch_jit_utils import rand_between_range
from smg_gym.utils.torch_jit_utils import quat_from_angle_axis

from smg_gym.tasks.rewards import compute_success_bonus_fall_penalty, get_failures, compute_success_cons_scalar

from smg_gym.utils.draw_utils import get_sphere_geom
from smg_gym.assets import add_assets_path

from smg_gym.tasks.allegro_object_task_params import AllegroObjectTaskDimensions
from smg_gym.tasks.allegro_object_task_params import object_properties
from smg_gym.tasks.allegro_object_task_params import robot_limits
from smg_gym.tasks.allegro_object_task_params import object_limits
from smg_gym.tasks.allegro_object_task_params import goal_limits
from smg_gym.tasks.allegro_object_task_params import robot_dof_gains
from smg_gym.tasks.allegro_object_task_params import robot_dof_properties
from smg_gym.tasks.allegro_object_task_params import control_joint_names
from smg_gym.tasks.allegro_object_task_params import cached_rand_obj_list

from smg_gym.tasks.domain_randomisation import DomainRandomizer

class BaseAllegro(VecTask):

    # dimensions useful for SMG hand + object tasks
    _dims = AllegroObjectTaskDimensions

    # properties of objects
    _object_properties = object_properties

    # limits of the robot (mapped later: str -> torch.tensor)
    _robot_limits = robot_limits

    # limits of the object (mapped later: str -> torch.tensor)
    _object_limits = object_limits

    # limits of the target (mapped later: str -> torch.tensor)
    _goal_limits = goal_limits

    # PD gains for the robot (mapped later: str -> torch.tensor)
    _robot_dof_gains = robot_dof_gains

    # limits and friction
    _robot_dof_properties = robot_dof_properties

    # actuated joints of the hand
    _control_joint_names = control_joint_names

    # Cached random object lists
    _cached_rand_obj_list = cached_rand_obj_list

    # History of state: Number of timesteps to save history for.
    # The length of list is the history of the state: 0: t, 1: t-1, 2: t-2, ... step.
    _state_history_len = 2

    # Hand joint states list([num. of instances, num. of dofs])
    _hand_joint_pos_history: Deque[torch.Tensor] = deque(maxlen=_state_history_len)
    _hand_joint_vel_history: Deque[torch.Tensor] = deque(maxlen=_state_history_len)

    # Fingertip tcp state list([num. of instances, num. of fingers, 13]) where 13: (pos, quat, linvel, angvel)
    _fingertip_tcp_state_history: Deque[torch.Tensor] = deque(maxlen=_state_history_len)

    # Object root state [num. of instances, 13] where 13: (pos, quat, linvel, angvel)
    _object_base_pos_history: Deque[torch.Tensor] = deque(maxlen=_state_history_len)
    _object_base_orn_history: Deque[torch.Tensor] = deque(maxlen=_state_history_len)

    def __init__(
        self,
        cfg,
        sim_device,
        graphics_device_id,
        headless
    ):

        # setup params
        self.cfg = cfg
        self.debug_viz = cfg["env"]["enable_debug_vis"]
        self.env_spacing = cfg["env"]["env_spacing"]
        self.obj_name = cfg["env"]["obj_name"]
        self.obj_dim_default = cfg["env"]["obj_dim"]
        self.use_obj_urdf = cfg["env"]["use_obj_urdf"]
        self.obj_urdf = cfg["env"]["obj_urdf"]
        self.dt = cfg["sim"]["dt"]

        # termination vars
        self.max_episode_length = cfg["env"]["episode_length"]

        # contact sensing
        self.enable_dof_force_sensors = cfg["env"]["enable_dof_force_sensors"]
        self.contact_sensor_modality = cfg["env"]["contact_sensor_modality"]
        self.contact_pose_range_sim = cfg["env"].get("contact_pose_range_sim", 1.0)
        self.contact_pose_range_real = cfg["env"].get("contact_pose_range_real", 1.0)
        self.contact_force_mag_range_sim = cfg["env"].get("contact_force_mag_range_sim", 1.0)
        self.contact_force_mag_range_real = cfg["env"].get("contact_force_mag_range_real", 1.0)

        # vision camera 
        self.enable_vision_camera = cfg["env"]["enable_vision_camera"]
        self.vision_modality = cfg["env"]["vision_modality"]
        self.camera_img_width = cfg["env"]["camera_img_width"]
        self.camera_img_height = cfg["env"]["camera_img_height"]

        # action params
        self.use_sim_pd_control = cfg["env"]["use_sim_pd_control"]
        self.actions_scale = cfg["env"]["actions_scale"]
        self.actions_ema = cfg["env"]["actions_ema"]
        self.use_cached_control_param = cfg["env"].get("use_cached_control_param", False)
        self.control_param_path = cfg["env"].get("control_param_path", None)

        # Stored sim param
        self.gravity = cfg["sim"]["gravity"] 

        # shared task randomisation params
        self.randomize = cfg["rand_params"]["randomize"]
        self.randomize_param_freq = cfg["rand_params"]["randomize_param_freq"]
        self.rand_hand_orn = cfg["rand_params"]["rand_hand_orn"]
        self.rand_hand_joints = cfg["rand_params"]["rand_hand_joints"]
        self.rand_joint_noise = self.cfg["rand_params"]["rand_joint_noise"]
        self.rand_obj_init_orn = cfg["rand_params"]["rand_obj_init_orn"]
        self.rand_obj_init_pos = cfg["rand_params"]["rand_obj_init_pos"]
        self.rand_obj_dim = cfg["rand_params"]["rand_obj_dim"]
        self.rand_obj_set_name = cfg["rand_params"]["rand_obj_set_name"]
        self.use_dim_list = cfg["rand_params"]["use_dim_list"]
        self.rand_obj_scale = cfg["rand_params"]["rand_obj_scale"]
        self.rand_obj_scale_list = cfg["rand_params"]["rand_obj_scale"]
        self.use_scale_list = cfg["rand_params"]["use_scale_list"]
        self.rand_obj_urdf = cfg["rand_params"]["rand_obj_urdf"]
        self.obj_urdf_list = cfg["rand_params"]["obj_urdf_list"]
        self.rand_obj_mass = cfg["rand_params"]["rand_obj_mass"]
        self.rand_obj_com = cfg["rand_params"]["rand_obj_com"]
        self.rand_forces = self.cfg["rand_params"]["rand_forces"]
        self.force_scale = self.cfg["rand_params"]["force_obj_mass_scale"]
        self.hand_gravity_forces = self.cfg["rand_params"]["hand_gravity_forces"]
        self.rand_disturbances = self.cfg["rand_params"]["rand_disturbances"]
        self.disturbance_force_scale = self.cfg["rand_params"]["disturbance_force_scale"]
        self.disturbance_force_prob = self.cfg["rand_params"]["disturbance_force_prob"]
        self.disturbance_force_decay = self.cfg["rand_params"].get("disturbance_force_decay", 0.99)
        self.rand_pd_gain_noise = self.cfg["rand_params"].get("rand_pd_gain_noise", False)
        self.p_gain_noise = self.cfg["rand_params"].get("p_gain_noise", 0.0)
        self.d_gain_noise = self.cfg["rand_params"].get("d_gain_noise", 0.0)
        self.contact_force_ema = self.cfg["rand_params"]["contact_force_ema"]
        self.rand_contact_pose_noise = self.cfg["rand_params"]["rand_contact_pose_noise"]
        self.rand_fingertip_pos_noise = self.cfg["rand_params"]["rand_fingertip_pos_noise"]
        self.rand_fingertip_orn_noise = self.cfg["rand_params"]["rand_fingertip_orn_noise"]
        self.rand_actions_noise = self.cfg["rand_params"]["rand_actions_noise"]
        self.rand_actions_noise_scale = self.cfg["rand_params"]["rand_actions_noise_scale"]

        self.cached_grasp_name = cfg["env"]["cached_grasp_name"]
        self.max_cached_grasp_size = self.cfg["env"]["max_cached_grasp_size"]

        self.local_cam_pos = gymapi.Vec3(-0.15, 0.15, 0.55)
        self.local_cam_target = gymapi.Vec3(0, 0, 0.32)

        super().__init__(config=cfg, sim_device=sim_device, graphics_device_id=graphics_device_id, headless=headless)

        # change viewer camera
        if self.viewer is not None:
            # cam_pos = gymapi.Vec3(2, 2, 2)
            # cam_target = gymapi.Vec3(0, 0, 1)
            # self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)
            cam_pos = self.local_cam_pos
            cam_target = self.local_cam_target
            self.gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(0.5, 0.5, 0.75), gymapi.Vec3(0, 0, 0.25))
            
            # create a window to display image
            if self.enable_vision_camera:
                self.window_name = 'render_window'
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        # initialize the buffers
        self._setup_tensors()

        # spaces for normalising observations
        self._setup_observation_normalisation()

        # inialize buffers that store history of observations
        self.initialize_state_history_buffers()

        # refresh all tensors
        self.refresh_tensors()

    def _setup_tensors(self):
        """
        Allocate memory to various buffers.
        """
        # change constant buffers from numpy/lists into torch tensors
        # limits for robot
        for limit_name in self._robot_limits:
            # extract limit simple-namespace
            limit_dict = self._robot_limits[limit_name].__dict__
            # iterate over namespace attributes
            for prop, value in limit_dict.items():
                limit_dict[prop] = torch.tensor(value, dtype=torch.float, device=self.device)

        for limit_name in self._object_limits:
            # extract limit simple-namespace
            limit_dict = self._object_limits[limit_name].__dict__
            # iterate over namespace attributes
            for prop, value in limit_dict.items():
                limit_dict[prop] = torch.tensor(value, dtype=torch.float, device=self.device)

        for limit_name in self._goal_limits:
            # extract limit simple-namespace
            limit_dict = self._goal_limits[limit_name].__dict__
            # iterate over namespace attributes
            for prop, value in limit_dict.items():
                limit_dict[prop] = torch.tensor(value, dtype=torch.float, device=self.device)

        # PD gains for actuation
        for gain_name, value in self._robot_dof_gains.items():
            self._robot_dof_gains[gain_name] = torch.tensor(value, dtype=torch.float, device=self.device)

        # get state tensors
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)

        if self.enable_dof_force_sensors:
            dof_force_tensor = self.gym.acquire_dof_force_tensor(self.sim)

        if self.contact_sensor_modality == 'ft_sensor':
            force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)

        # get useful numbers
        self.n_sim_bodies = self.gym.get_sim_rigid_body_count(self.sim)
        self.n_env_bodies = self.gym.get_sim_rigid_body_count(self.sim) // self.num_envs

        # create views of actor_root tensor
        # shape = (num_environments, num_actors * 13)
        # 13 -> position([0:3]), rotation([3:7]), linear velocity([7:10]), angular velocity([10:13])
        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor).view(-1, 13)

        # create views of dof tensor
        # Shape = (num_environments * num_hand_dof, 2)
        # 2 -> position([0]), velocity([1])
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.n_hand_dofs, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.n_hand_dofs, 2)[..., 1]
        self.prev_dof_pos = torch.zeros_like(self.dof_pos)

        # create views of rigid body states
        # shape = (num_environments, num_bodies * 13)
        # 13 -> position([0:3]), rotation([3:7]), linear velocity([7:10]), angular velocity([10:13])
        self.rigid_body_tensor = gymtorch.wrap_tensor(rigid_body_tensor).view(self.num_envs, self.n_env_bodies, 13)

        # create views of contact_force tensor. Obtains the contact force for every rigid body
        # default shape = (n_envs, n_bodies * 3)
        self.contact_force_tensor = gymtorch.wrap_tensor(contact_force_tensor).view(self.num_envs, self.n_env_bodies, 3)

        if self.contact_sensor_modality == 'ft_sensor':
            self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(
                self.num_envs, self._dims.NumFingers.value, self._dims.WrenchDim.value
            )
        else:
            self.force_sensor_tensor = torch.zeros(
                size=(self.num_envs, self._dims.NumFingers.value, self._dims.WrenchDim.value)
            )

        if self.enable_dof_force_sensors:
            self.dof_force_tensor = gymtorch.wrap_tensor(dof_force_tensor).view(
                self.num_envs, self._dims.JointTorqueDim.value
            )
        else:
            self.dof_force_tensor = torch.zeros(
                size=(self.num_envs, self._dims.JointTorqueDim.value)
            )

        # setup force reading tracking for force delay implementation
        self.prev_net_tip_contact_forces = torch.zeros((self.num_envs, 
                                                        self._dims.NumFingers.value, self._dims.VecDim.value), 
                                                        dtype=torch.float, device=self.device)

        # get camera tensors
        if self.enable_vision_camera:
            self.camera_tensors = []
            # self.camera_rbga_tensors = torch.zeros((self.num_envs, self.camera_img_height, self.camera_img_width, 4), dtype=torch.uint8, device=self.device)
            self.camera_view_matrixs = []
            self.camera_proj_matrixs = []
            for i in range(self.num_envs):
                if self.vision_modality == 'rgb':
                    camera_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, self.envs[i], self.camera_handles[i], gymapi.IMAGE_COLOR)
                    torch_cam_tensor = gymtorch.wrap_tensor(camera_tensor)
                elif self.vision_modality in ['depth', 'point_cloud']:
                    camera_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, self.envs[i], self.camera_handles[i], gymapi.IMAGE_DEPTH)
                    torch_cam_tensor = gymtorch.wrap_tensor(camera_tensor)
                else:
                    msg = f"Invalid vision modality specified. Input: {self.vision_modality} not in ['rgb', 'depth', 'point_cloud']."
                    raise ValueError(msg)
                
                cam_vinv = torch.inverse((torch.tensor(self.gym.get_camera_view_matrix(self.sim, self.envs[i], self.camera_handles[i])))).to(self.device)
                cam_proj = torch.tensor(self.gym.get_camera_proj_matrix(self.sim, self.envs[i], self.camera_handles[i]), device=self.device)

                self.camera_tensors.append(torch_cam_tensor)
                # self.camera_rbga_tensors[i] = torch_cam_tensor
                self.camera_view_matrixs.append(cam_vinv)
                self.camera_proj_matrixs.append(cam_proj)

        # setup tensors for forces applied to simulation
        self.applied_forces = torch.zeros((self.num_envs, self.n_env_bodies, 3), dtype=torch.float, device=self.device)
        self.current_force_apply_axis = torch.zeros(size=(self.num_envs, 3), device=self.device)
        self.disturbance_force = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)

        # Setup tensors for gravity
        self.gravity = to_torch(self.gravity, dtype=torch.float, device=self.device) 
        self.obj_force_vector = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)

        # setup useful incices
        self.x_unit_tensor = to_torch([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = to_torch([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = to_torch([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))

        # setup goal / successes buffers
        self.accum_rew_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.reset_goal_buf = self.reset_buf.clone()
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)
        self.rotation_counts = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.total_successes = 0
        self.total_resets = 0
        self.total_steps = 0
        self.total_env_steps = 0
        
    def _setup_observation_normalisation(self):
        """
        Configures the observations, state and action spaces.
        """

        # Note: This is order sensitive.
        # observations should be appended in the same order as defined in the config
        def get_scale_limits(cfg):
            scale_low, scale_high = [], []
            for key in cfg:
                if cfg[key]:
                    if key in self._robot_limits.keys():
                        scale_low.append(self._robot_limits[key].low)
                        scale_high.append(self._robot_limits[key].high)
                    elif key in self._object_limits.keys():
                        scale_low.append(self._object_limits[key].low)
                        scale_high.append(self._object_limits[key].high)
                    elif key in self._goal_limits.keys():
                        scale_low.append(self._goal_limits[key].low)
                        scale_high.append(self._goal_limits[key].high)
            return scale_low, scale_high

        obs_scale_low, obs_scale_high = get_scale_limits(self.cfg["enabled_obs"])
        self._observations_scale.low = torch.cat(obs_scale_low * self.num_obs_steps)
        self._observations_scale.high = torch.cat(obs_scale_high * self.num_obs_steps)

        if self.cfg["asymmetric_obs"]:
            state_scale_low, state_scale_high = get_scale_limits(self.cfg["enabled_states"])
            self._states_scale.low = torch.cat(state_scale_low)
            self._states_scale.high = torch.cat(state_scale_high)

        if self.cfg["priv_obs"]:
            priv_obs_scale_low, priv_obs_scale_high = get_scale_limits(self.cfg["enabled_priv_obs"])
            self._priv_obs_scale.low = torch.cat(priv_obs_scale_low)
            self._priv_obs_scale.high = torch.cat(priv_obs_scale_high)

        if self.cfg["history_obs"]:
            history_obs_scale_low, history_obs_scale_high = get_scale_limits(self.cfg["enabled_history_obs"])
            self._history_obs_scale.low = torch.cat(history_obs_scale_low)
            self._history_obs_scale.high = torch.cat(history_obs_scale_high)

        # check that dimensions match observations
        if self._observations_scale.low.shape[0] != self.num_obs or self._observations_scale.high.shape[0] != self.num_obs:
            msg = f"Observation scaling dimensions mismatch. " \
                  f"\tLow: {self._observations_scale.low.shape[0]}, " \
                  f"\tHigh: {self._observations_scale.high.shape[0]}, " \
                  f"\tExpected: {self.num_obs}."
            raise AssertionError(msg)

        if self.cfg["asymmetric_obs"]:
            if self._states_scale.low.shape[0] != self.num_states or self._states_scale.high.shape[0] != self.num_states:
                msg = f"States scaling dimensions mismatch. " \
                      f"\tLow: {self._states_scale.low.shape[0]}, " \
                      f"\tHigh: {self._states_scale.high.shape[0]}, " \
                      f"\tExpected: {self.num_states}."
                raise AssertionError(msg)
            
        if self.cfg["priv_obs"]:
            if self._priv_obs_scale.low.shape[0] != self.num_priv_obs or self._priv_obs_scale.high.shape[0] != self.num_priv_obs:
                msg = f"Priviliged obs scaling dimensions mismatch. " \
                      f"\tLow: {self._priv_obs_scale.low.shape[0]}, " \
                      f"\tHigh: {self._priv_obs_scale.high.shape[0]}, " \
                      f"\tExpected: {self.num_priv_obs}."
                raise AssertionError(msg)
            
        if self.cfg["history_obs"]:
            if self._history_obs_scale.low.shape[0] != self.history_obs_size[1] or self._history_obs_scale.high.shape[0] != self.history_obs_size[1]:
                msg = f"Priviliged obs scaling dimensions mismatch. " \
                      f"\tLow: {self._history_obs_scale.low.shape[0]}, " \
                      f"\tHigh: {self._history_obs_scale.high.shape[0]}, " \
                      f"\tExpected: {self.history_obs_size[1]}."
                raise AssertionError(msg)

    def initialize_state_history_buffers(self):
        for _ in range(self._state_history_len):
            self._hand_joint_pos_history.append(
                torch.zeros(size=(self.num_envs, self.n_hand_dofs), dtype=torch.float32, device=self.device)
            )
            self._hand_joint_vel_history.append(
                torch.zeros(size=(self.num_envs, self.n_hand_dofs), dtype=torch.float32, device=self.device)
            )
            self._object_base_pos_history.append(
                torch.zeros(size=(self.num_envs, self._dims.PosDim.value), dtype=torch.float32, device=self.device)
            )
            self._object_base_orn_history.append(
                torch.zeros(size=(self.num_envs, self._dims.OrnDim.value), dtype=torch.float32, device=self.device)
            )

    def create_sim(self):
        self.dt = self.sim_params.dt
        self.sim = super().create_sim(self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._create_envs(self.num_envs, self.env_spacing, int(np.sqrt(self.num_envs)))

        # setup domain randomisation
        self.apply_dr = self.cfg['domain_randomization']['randomize']
        self.dr_params = self.cfg['domain_randomization']['dr_params']
        self.domain_randomizer = DomainRandomizer(
            self.sim,
            self.gym,
            self.envs,
            self.apply_dr,
            self.dr_params,
            self.num_envs
        )

        # If randomizing, apply once immediately on startup before the fist sim step
        if self.apply_dr:
            self.domain_randomizer.apply_domain_randomization(
                randomize_buf=None,
                reset_buf=None,
                sim_initialized=self.sim_initialized
            )

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.distance = 0.025
        plane_params.static_friction = 0.0
        plane_params.dynamic_friction = 0.0
        plane_params.restitution = 0

        self.gym.add_ground(self.sim, plane_params)

    def _setup_hand(self):

        asset_root = add_assets_path('robot_assets/allegro_hora')
        asset_file = self.cfg['env']['hand_name']

        # Load saved control paramas
        if self.use_cached_control_param:
            save_param_dir = os.path.join(
                os.path.dirname(__file__),
                '../saved_control_param',
                self.control_param_path,
            )
            self._robot_dof_gains["p_gains"] = np.load(os.path.join(save_param_dir, 'best_p_gains.npy'))
            self._robot_dof_gains["d_gains"] = np.load(os.path.join(save_param_dir, 'best_d_gains.npy'))
            self._robot_dof_properties["masses"] = np.load(os.path.join(save_param_dir, 'best_link_masses.npy'))
            self._robot_dof_properties["friction"] = np.load(os.path.join(save_param_dir, 'best_link_friction.npy'))
            self._robot_dof_properties["armature"] = np.load(os.path.join(save_param_dir, 'best_link_armature.npy'))
            print('Loading control param from ', save_param_dir)

        asset_options = gymapi.AssetOptions()
        asset_options.disable_gravity = False
        asset_options.fix_base_link = True
        asset_options.override_com = True
        asset_options.override_inertia = True
        asset_options.collapse_fixed_joints = False
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01
        asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        asset_options.flip_visual_attachments = False
        asset_options.convex_decomposition_from_submeshes = True
        asset_options.vhacd_enabled = False
        asset_options.armature = 0.00001
        if self.physics_engine == gymapi.SIM_PHYSX:
            asset_options.use_physx_armature = True

        self.hand_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        # set default hand link properties
        hand_props = self.gym.get_asset_rigid_shape_properties(self.hand_asset)
        for p in hand_props:
            p.friction = 10.0                   # set high to not allow slip
            p.torsion_friction = 10.0           # set high to not allow twisting under gravitational forces
            p.rolling_friction = 0.0            # set low to allow objects to easily roll agaist the fingertips
            p.restitution = 0.0                 # set as zero to remove any bouncing
            # p.thickness = 0.001
        self.gym.set_asset_rigid_shape_properties(self.hand_asset, hand_props)

        # # TODO: remove hardcoded tip indices (be careful of merged fixed links)
        # # set the tip dynamics
        # tip_shape_indices = [7, 14, 21, 28]
        # # tip_shape_indices = [8, 16, 24, 32]
        # for idx in tip_shape_indices:
        #     p = hand_props[idx]
        #     p.friction = 2.0
        #     p.torsion_friction = 1.0
        #     p.rolling_friction = 0.0
        #     p.restitution = 0.0
        #     # p.thickness = 0.001
        # self.gym.set_asset_rigid_shape_properties(self.hand_asset, hand_props)

        self.control_joint_dof_indices = [
            self.gym.find_asset_dof_index(self.hand_asset, name) for name in self._control_joint_names
        ]
        self.control_joint_dof_indices = to_torch(self.control_joint_dof_indices, dtype=torch.long, device=self.device)

        # Links that are connected to controlled joints 
        hand_body_names = self.gym.get_asset_rigid_body_names(self.hand_asset)
        joint_link_names = [name for name in hand_body_names if ".0" in name]
        self.joint_link_idx = [
            self.gym.find_asset_rigid_body_index(self.hand_asset, name) for name in joint_link_names
        ]

        # get counts from hand asset
        self.n_hand_bodies = self.gym.get_asset_rigid_body_count(self.hand_asset)
        self.n_hand_shapes = self.gym.get_asset_rigid_shape_count(self.hand_asset)
        self.n_hand_dofs = self.gym.get_asset_dof_count(self.hand_asset)

        # target tensor for updating
        self.target_dof_pos = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)
        self.target_dof_vel = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)
        self.target_dof_eff = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)

        # init tensor for reference
        self.init_dof_pos = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)
        self.init_dof_vel = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)
        self.init_dof_eff = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)

        # Setup control paramas
        self.p_gains = to_torch(self._robot_dof_gains["p_gains"], 
                                dtype=torch.float, 
                                device=self.device).repeat(self.num_envs, 1)
        self.d_gains = to_torch(self._robot_dof_gains["d_gains"], 
                                dtype=torch.float, 
                                device=self.device).repeat(self.num_envs, 1)
        self.link_masses = to_torch(self._robot_dof_properties['masses'], 
                            dtype=torch.float, 
                            device=self.device).unsqueeze(-1).repeat(self.num_envs, 1, 1)
    
        # load saved grasps from cache
        if self.cfg['env']['use_cached_grasps']:
            self._load_cached_grasps()

        # Set up default hand position and orientation
        self.default_hand_pos = to_torch((0, 0, 0.25), dtype=torch.float, device=self.device)
        self.default_hand_orn = to_torch(self._robot_dof_properties["robot_orn_init"], dtype=torch.float, device=self.device)

        self.base_hand_pos = self.default_hand_pos.repeat(self.num_envs, 1)
        self.base_hand_orn = self.default_hand_orn.repeat(self.num_envs, 1)

    def _load_cached_grasps(self):

        # Load an array of cached grasp based on urfg list
        if self.use_obj_urdf:
            if self.randomize and self.rand_obj_urdf:
                self.loaded_grasping_states = torch.zeros((0,
                                                self.max_cached_grasp_size, 
                                                self._dims.JointPositionDim.value + self._dims.PoseDim.value),
                                                dtype=torch.float, device=self.device)
                for obj_urdf_name in self.obj_urdf_list:
                    save_file = os.path.join(
                            os.path.dirname(__file__),
                            '../saved_grasps/allegro',
                            f'urdfs_{self.rand_obj_set_name}/{self.cached_grasp_name}_grasps_{obj_urdf_name}.npy'
                        )
                    loaded_grasps = torch.from_numpy(np.load(
                        save_file
                    )).float().to(self.device).unsqueeze(0)

                    self.loaded_grasping_states = torch.cat([
                        self.loaded_grasping_states,
                        loaded_grasps
                    ])

                print('Loading grasps from {} {} with each object has {} samples'.format(save_file, self.obj_urdf_list, len(loaded_grasps[0])))

            else:
                save_file = os.path.join(
                        os.path.dirname(__file__),
                        '../saved_grasps/allegro',
                        f'urdfs_{self.rand_obj_set_name}/{self.cached_grasp_name}_grasps_{self.obj_urdf}.npy')
                self.loaded_grasping_states = torch.from_numpy(np.load(
                    save_file
                )).float().to(self.device)
                print('Loading a single object {}, number of loaded grasps from {}: {} samples'.format(self.obj_urdf, save_file, len(self.loaded_grasping_states)))

        else:
            # load an array of grasps based on the object list and dim list 
            if self.randomize and self.rand_obj_dim and self.use_dim_list:
                self.num_obj = len(self._cached_rand_obj_list)
                self.loaded_grasping_states = torch.zeros((0,
                                                self.max_cached_grasp_size, 
                                                self._dims.JointPositionDim.value + self._dims.PoseDim.value),
                                                dtype=torch.float, device=self.device)
                
                current_obj_id_start_idx = 0
                self.obj_id_start_idx = {}
                for obj_id, obj_dim_list in self._cached_rand_obj_list.items():

                    # Store obj id indicies
                    num_obj_dims = len(obj_dim_list)
                    self.obj_id_start_idx[obj_id] = current_obj_id_start_idx
                    current_obj_id_start_idx += num_obj_dims
                    
                    for i in range(num_obj_dims):
                        s = obj_dim_list[i]
                        save_file = os.path.join(
                            os.path.dirname(__file__),
                            '../saved_grasps/allegro',
                            f'{obj_id}_{self.rand_obj_set_name}/{self.cached_grasp_name}_grasps_r{str(s[0]).replace(".", "")}w{str(s[1]).replace(".", "")}.npy'
                        )
                        loaded_grasps= torch.from_numpy(np.load(
                            save_file
                        )).float().to(self.device).unsqueeze(0)

                        self.loaded_grasping_states = torch.cat([
                            self.loaded_grasping_states,
                            loaded_grasps
                        ])

                    print(f'Loading grasps for a {obj_id} dim list from set {self.rand_obj_set_name}: ', obj_dim_list)
                print('Number of loaded grasps for each object dim: ', len(loaded_grasps[0]))

            # Load a grasps for an object with single dimension
            else:
                if self.obj_dim_default:
                    s = self.obj_dim_default
                else:
                    s = [self._object_properties[self.obj_name]['radius'], self._object_properties[self.obj_name]['width']]
                save_file = os.path.join(
                    os.path.dirname(__file__),
                    '../saved_grasps/allegro',
                    f'{self.obj_name}_{self.rand_obj_set_name}/grasps_r{str(s[0]).replace(".", "")}w{str(s[1]).replace(".", "")}_{self.cached_grasp_name}.npy'
                )
                self.loaded_grasping_states = torch.from_numpy(np.load(
                    save_file
                )).float().to(self.device)
                print('Loading a single object, number of loaded grasps from {}: {}'.format(save_file, len(self.loaded_grasping_states)))

    def _load_obj_assets(self, asset_options):
        
        if self.use_obj_urdf:
            asset_root = add_assets_path('object_assets')
            object_asset_file = f"{self.env_obj_choice}/model.urdf"
            obj_asset = self.gym.load_asset(
                self.sim, 
                asset_root, 
                object_asset_file, 
                asset_options
            )
            obj_dim = [0.0, 0.0]
        else:
            if self.env_obj_choice == 'sphere':
                obj_asset = self.gym.create_sphere(
                    self.sim,
                    self.sphere_radius,
                    asset_options
                )
                obj_dim = [self.sphere_radius, self.sphere_radius]
            elif self.env_obj_choice == 'box':
                obj_asset = self.gym.create_box(
                    self.sim,
                    self.box_size[0],
                    self.box_size[0],
                    self.box_size[1],
                    asset_options
                )
                obj_dim = [self.box_size[0], self.box_size[1]]
            elif self.env_obj_choice == 'capsule':
                obj_asset = self.gym.create_capsule(
                    self.sim,
                    self.capsule_radius,
                    self.capsule_width,
                    asset_options
                )
                obj_dim = [self.capsule_radius, self.capsule_width]
            elif self.env_obj_choice == 'pen':
                self.obj_asset = self.gym.create_capsule(
                    self.sim,
                    self.pen_radius,
                    self.pen_width,
                    asset_options
                )
                obj_dim = [self.pen_radius, self.pen_width]

        return obj_asset, obj_dim
    
    def _choose_env_object(self):
        
        if self.use_obj_urdf:
            if self.rand_obj_urdf:
                self.env_obj_id = np.random.randint(len(self.obj_urdf_list))
                self.env_obj_choice = self.obj_urdf_list[self.env_obj_id]
            else:
                self.env_obj_choice = self.obj_urdf
                self.env_obj_id = 0
            self.env_obj_color = gymapi.Vec3(1, 0, 0)
            return None
        else:
            if self.rand_obj_dim:
                self.env_obj_choice = np.random.choice(list(self._cached_rand_obj_list.keys()))
            else:
                self.env_obj_choice = self.obj_name

        if self.env_obj_choice == 'sphere':
            self.env_obj_color = gymapi.Vec3(1, 0, 0)
            if self.rand_obj_dim:
                if self.use_dim_list:
                    env_obj_dim_id = np.random.randint(len(self._cached_rand_obj_list[self.env_obj_choice]))
                    dim = self._cached_rand_obj_list[self.env_obj_choice][env_obj_dim_id]
                    self.sphere_radius = dim[0]

                    if self.cfg["env"]["use_cached_grasps"]:
                        self.env_obj_id =  self.obj_id_start_idx[self.env_obj_choice] + env_obj_dim_id
                    else:
                        self.env_obj_id = 0
                else:
                    self.sphere_radius = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['radius_llim'],
                        self._object_properties[self.env_obj_choice]['radius_ulim']
                    )
            else:
                if self.obj_dim_default[0] != self.obj_dim_default[1]:
                    msg = f"Invalid circular dimension specified for sphere. Input: {self.obj_dim_default} is not spherical."
                    raise ValueError(msg)

                self.sphere_radius = self.obj_dim_default[0] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['radius']

        elif self.env_obj_choice == 'box':
            self.env_obj_color = gymapi.Vec3(0, 0, 1)
            if self.rand_obj_dim:
                if self.use_dim_list:
                    env_obj_dim_id = np.random.randint(len(self._cached_rand_obj_list[self.env_obj_choice]))
                    dim = self._cached_rand_obj_list[self.env_obj_choice][env_obj_dim_id]
                    self.box_size = [dim[0] + np.random.uniform(0, 0.0019), dim[1] + np.random.uniform(0, 0.0019)]

                    if self.cfg["env"]["use_cached_grasps"]:
                        self.env_obj_id =  self.obj_id_start_idx[self.env_obj_choice] + env_obj_dim_id
                    else:
                        self.env_obj_id = 0
                else:
                    self.box_size = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['size_llims'],
                        self._object_properties[self.env_obj_choice]['size_ulims']
                    )
            else:
                self.box_size = [self.obj_dim_default[0],  self.obj_dim_default[1]] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['size']

        elif self.env_obj_choice == 'capsule':
            self.env_obj_color = gymapi.Vec3(0, 1, 0)
            if self.rand_obj_dim:
                if self.use_dim_list:
                    env_obj_dim_id = np.random.randint(len(self._cached_rand_obj_list[self.env_obj_choice]))
                    dim = self._cached_rand_obj_list[self.env_obj_choice][env_obj_dim_id]
                    self.capsule_radius = dim[0] + np.random.uniform(0, 0.0019)
                    self.capsule_width = dim[1] + np.random.uniform(0, 0.0019)

                    if self.cfg["env"]["use_cached_grasps"]:
                        self.env_obj_id =  self.obj_id_start_idx[self.env_obj_choice] + env_obj_dim_id
                    else:
                        self.env_obj_id = 0
                else:
                    self.capsule_radius = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['radius_llim'],
                        self._object_properties[self.env_obj_choice]['radius_ulim']
                    )
                    self.capsule_width = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['width_llim'],
                        self._object_properties[self.env_obj_choice]['width_ulim']
                    )
            else:
                self.capsule_radius = self.obj_dim_default[0] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['radius']
                self.capsule_width = self.obj_dim_default[1] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['width']

        elif self.env_obj_choice == 'pen':
            self.env_obj_color = gymapi.Vec3(0, 1, 0)
            if self.rand_obj_dim:
                if self.use_dim_list:
                    env_obj_dim_id = np.random.randint(len(self._cached_rand_obj_list[self.env_obj_choice][self.env_obj_choice]))
                    dim = self._cached_rand_obj_list[self.env_obj_choice][env_obj_dim_id]
                    self.pen_radius = dim[0]
                    self.pen_width = dim[1]

                    if self.cfg["env"]["use_cached_grasps"]:
                        self.env_obj_id =  self.obj_id_start_idx[self.env_obj_choice] + env_obj_dim_id
                    else:
                        self.env_obj_id = 0
                else:
                    self.pen_radius = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['radius_llim'],
                        self._object_properties[self.env_obj_choice]['radius_ulim']
                    )
                    self.pen_width = np.random.uniform(
                        self._object_properties[self.env_obj_choice]['width_llimf'],
                        self._object_properties[self.env_obj_choice]['width_ulim']
                    )
            else:
                self.pen_radius = self.obj_dim_default[0] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['radius']
                self.pen_width = self.obj_dim_default[1] if self.obj_dim_default else self._object_properties[self.env_obj_choice]['width']

        else:
            msg = f"Invalid object specified. Input: {self.obj_name} not in ['sphere', 'box', 'capsule', 'pen]."
            raise ValueError(msg)
        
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

        # Define obj scale randomization
        if self.randomize and self.rand_obj_scale: 
            if self.use_scale_list:
                selected_scale = random.choice(self.rand_obj_scale_list)
                obj_scale = np.random.uniform(selected_scale - 0.025, selected_scale + 0.025)
            else:
                obj_scale = np.random.uniform(low=self._object_properties["object_scale"].rand_llim, 
                                              high=self._object_properties["object_scale"].rand_ulim)
        else:
            obj_scale = self._object_properties["object_scale"].default
        
        return obj_mass, obj_com, obj_scale


    def _setup_obj(self):

        asset_options = gymapi.AssetOptions()
        asset_options.disable_gravity = False
        asset_options.fix_base_link = False
        asset_options.override_com = False
        asset_options.override_inertia = False
        asset_options.angular_damping = 0.0
        asset_options.linear_damping = 0.0
        asset_options.max_linear_velocity = 10.0
        asset_options.max_angular_velocity = 5.0
        asset_options.thickness = 0.001
        asset_options.convex_decomposition_from_submeshes = True
        asset_options.flip_visual_attachments = False
        asset_options.vhacd_enabled = False
        self.obj_asset, self.obj_dim = self._load_obj_assets(asset_options)

        # set object properties
        obj_props = self.gym.get_asset_rigid_shape_properties(self.obj_asset)
        for p in obj_props:
            p.friction = 10.0
            p.torsion_friction = 10.0
            p.rolling_friction = 0.0
            p.restitution = 0.0
            # p.thickness = 0.001
        self.gym.set_asset_rigid_shape_properties(self.obj_asset, obj_props)

        # set initial state for the object
        # For smg
        # self.default_obj_pos = (0.0, -0.016, 0.25)
        # self.default_obj_pos = (0.0, -0.0, 0.245)
        # self.default_obj_pos = (0.0, -0.0, 0.235)

        # For allegro
        # self.default_obj_pos = (0.0, -0.02, 0.365)
        # self.default_obj_pos = (0.0, -0.02, 0.34)

        # Obtain default obj pos for center pos of rotation
        # if self.cfg['env']['use_cached_grasps']:
        #     # obj_pos_handframe = self.loaded_grasping_states[... , self._dims.JointPositionDim.value:self._dims.JointPositionDim.value+self._dims.PosDim.value].clone()
        #     # self.default_obj_pos_handframe = torch.mean(obj_pos_handframe, dim=tuple(range(obj_pos_handframe.dim() - 1))).repeat(self.num_envs, 1)
        #     # self.default_obj_pos = self._object_properties["object_pos_init"].default

        #     # If grasp is saved in world frame, get averaged world frame position and convert to averaged handframe position
        #     obj_pos = self.loaded_grasping_states[... , self._dims.JointPositionDim.value:self._dims.JointPositionDim.value+self._dims.PosDim.value].clone()
        #     self.default_obj_pos = torch.mean(obj_pos, dim=tuple(range(obj_pos.dim() - 1)))
        #     self.default_obj_pos_handframe = self.world_to_frame_pos(self.default_obj_pos.repeat(self.num_envs, 1),
        #                                                              frame_pos=self.default_base_hand_pos,
        #                                                              frame_orn=self.default_base_hand_orn)

        #     # self.obj_displacement_tensor = self.default_obj_pos.clone()

        # if object_pos_init is in the hand frame
        default_obj_pos_handframe = to_torch(self._object_properties["object_pos_init"].default, dtype=torch.float, device=self.device)
        self.default_obj_pos = self.frame_to_world_pos(default_obj_pos_handframe.unsqueeze(0),
                                                        frame_pos=self.default_hand_pos.unsqueeze(0),
                                                        frame_orn=self.default_hand_orn.unsqueeze(0))[0]
        self.default_obj_pos_handframe = default_obj_pos_handframe.repeat(self.num_envs, 1)

        if self.obj_name == 'capsule' or self.obj_name == 'pen':
            self.default_obj_orn = (np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)
        else:
            self.default_obj_orn = (0.0, 0.0, 0.0, 1.0)

        self.default_obj_linvel = (0.0, 0.0, 0.0)
        self.default_obj_angvel = (0.0, 0.0, 0.1)

        self.obj_state_dim = self._dims.PosDim.value + self._dims.OrnDim.value

        # set up init obj info for reference
        self.init_obj_pos = torch.zeros(size=(self.num_envs, 3), dtype=torch.float, device=self.device)
        self.init_obj_orn = torch.zeros(size=(self.num_envs, 4), dtype=torch.float, device=self.device)
        self.prev_obj_pos = torch.zeros(size=(self.num_envs, 3), dtype=torch.float, device=self.device)
        self.prev_obj_orn = torch.zeros(size=(self.num_envs, 4), dtype=torch.float, device=self.device)

    def _setup_goal(self):
        asset_options = gymapi.AssetOptions()
        asset_options.disable_gravity = True
        asset_options.fix_base_link = True
        asset_options.override_com = True
        asset_options.override_inertia = True
        self.goal_asset, _ = self._load_obj_assets(asset_options)

        # set initial state of goal
        self.default_goal_pos = (-0.2, -0.06, 0.4)

        if self.obj_name == 'capsule' or self.obj_name == 'pen':
            self.default_goal_orn = (np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)
        else:
            self.default_goal_orn = (0.0, 0.0, 0.0, 1.0)

        self.goal_displacement_tensor = to_torch(self.default_goal_pos, dtype=torch.float, device=self.device)

    def _setup_keypoints(self):

        self.kp_dist = 0.06
        self.n_keypoints = self._dims.NumKeypoints.value

        self.obj_kp_positions = torch.zeros(size=(self.num_envs, self.n_keypoints, 3), device=self.device)
        self.goal_kp_positions = torch.zeros(size=(self.num_envs, self.n_keypoints, 3), device=self.device)

        self.kp_basis_vecs = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ], device=self.device)

        self.kp_geoms = []
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(1, 0, 0)))
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(0, 1, 0)))
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(0, 0, 1)))
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(1, 1, 0)))
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(0, 1, 1)))
        self.kp_geoms.append(get_sphere_geom(rad=0.005, color=(1, 0, 1)))

    def _setup_cameras(self):

        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = self.camera_img_width
        self.camera_props.height = self.camera_img_height
        self.camera_props.enable_tensors = True
        self.camera_props.horizontal_fov = 75.0
        self.camera_props.near_plane = 0.05
        self.camera_props.far_plane = 100

    def _create_envs(self, num_envs, spacing, num_per_row):
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        # create assets and variables that are fixed per env
        self._setup_hand()
        self._setup_keypoints()

        # get indices useful for tracking contacts and fingertip positions
        self._setup_fingertip_tracking()
        self._setup_contact_tracking()

        # set up camera properties 
        if self.enable_vision_camera:
            self._setup_cameras()

        # collect useful indeces and handles
        self.envs = []
        self.hand_actor_handles = []
        self.hand_indices = []
        self.obj_actor_handles = []
        self.obj_indices = []
        self.goal_actor_handles = []
        self.goal_indices = []

        self.obj_choice = []
        self.obj_masses = []
        self.obj_dims = []
        self.obj_scales = []
        self.obj_com = []

        if (self.rand_obj_dim and self.use_dim_list) or (self.use_obj_urdf and self.rand_obj_urdf):
            self.obj_ids = []

        if self.enable_vision_camera:
            self.camera_handles = []

        for i in range(self.num_envs):

            # create assets and variables that change per env
            self._choose_env_object()
            self._setup_obj()
            self._setup_goal()

            # create env instance
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)

            # setup hand
            hand_actor_handle = self._create_hand_actor(env_ptr, i)
            hand_idx = self.gym.get_actor_index(env_ptr, hand_actor_handle, gymapi.DOMAIN_SIM)

            # setup obj
            obj_actor_handle, env_obj_mass, env_obj_com, env_obj_scale = self._create_obj_actor(env_ptr)
            obj_idx = self.gym.get_actor_index(env_ptr, obj_actor_handle, gymapi.DOMAIN_SIM)

            # setup goal
            goal_actor_handle = self._create_goal_actor(env_ptr)
            goal_idx = self.gym.get_actor_index(env_ptr, goal_actor_handle, gymapi.DOMAIN_SIM)

            # create cameras
            if self.enable_vision_camera:
                camera_handle = self._create_camera(env_ptr)

            # append handles and indeces
            self.envs.append(env_ptr)
            self.hand_actor_handles.append(hand_actor_handle)
            self.hand_indices.append(hand_idx)
            self.obj_actor_handles.append(obj_actor_handle)
            self.obj_indices.append(obj_idx)
            self.goal_actor_handles.append(goal_actor_handle)
            self.goal_indices.append(goal_idx)
            self.obj_choice.append(self.env_obj_choice)
            self.obj_masses.append(env_obj_mass)
            self.obj_dims.append(self.obj_dim)
            self.obj_scales.append(env_obj_scale)
            self.obj_com.append(env_obj_com)

            if (self.rand_obj_dim and self.use_dim_list) or (self.use_obj_urdf and self.rand_obj_urdf):
                self.obj_ids.append(self.env_obj_id)

            if self.enable_vision_camera:
                self.camera_handles.append(camera_handle)

        # convert indices to tensors
        self.hand_indices = to_torch(self.hand_indices, dtype=torch.long, device=self.device)
        self.obj_indices = to_torch(self.obj_indices, dtype=torch.long, device=self.device)
        self.goal_indices = to_torch(self.goal_indices, dtype=torch.long, device=self.device)

        # Convert obj info
        self.obj_masses = to_torch(self.obj_masses, dtype=torch.float, device=self.device)
        self.applied_obj_masses = self.obj_masses.clone()
        self.obj_dims = to_torch(self.obj_dims, dtype=torch.float, device=self.device)
        self.obj_scales = to_torch(self.obj_scales, dtype=torch.float, device=self.device)
        self.obj_com = to_torch(self.obj_com, dtype=torch.float, device=self.device).squeeze()
        if (self.rand_obj_dim and self.use_dim_list) or (self.use_obj_urdf and self.rand_obj_urdf):
            self.obj_ids = to_torch(self.obj_ids, dtype=torch.int32, device=self.device)

    def _create_hand_actor(self, env_ptr, env_num):

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.default_hand_pos)
        pose.r = gymapi.Quat(*self.default_hand_orn)

        self.gym.begin_aggregate(env_ptr, self.n_hand_bodies, self.n_hand_shapes, True)

        # handle = self.gym.create_actor(
        #     env_ptr,
        #     self.hand_asset,
        #     pose,
        #     "hand",
        #     -1,
        #     -1
        # )

        handle = self.gym.create_actor(
            env_ptr,
            self.hand_asset,
            pose,
            "hand",
            0,
            0
        )

        # enable joint force sensors
        if self.enable_dof_force_sensors:
            self.gym.enable_actor_dof_force_sensors(env_ptr, handle)

        # Configure DOF properties and shape properties
        hand_dof_props = self.gym.get_actor_dof_properties(env_ptr, handle)
        hand_body_props = self.gym.get_actor_rigid_body_properties(env_ptr, handle)

        # Check filters
        # shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, handle)
        # count = 0
        # rigid_body_names = self.gym.get_actor_rigid_body_names(env_ptr, handle)
        # indices = self.gym.get_actor_rigid_body_shape_indices(env_ptr, handle)
        # for index in range(len(rigid_body_names)):
        #     if indices[index].count:
        #         filter = shape_props[count].filter
        #         count += 1
        #     else:
        #         filter = None
        #     print("{} {}: count {} start{} collision filter {} ".format(index, rigid_body_names[index], indices[index].count, indices[index].start, filter))

        # set dof properites based on the control mode
        for dof_index in range(self.n_hand_dofs):

            # Use Isaacgym PD control
            if self.use_sim_pd_control:

                if self.cfg["env"]["command_mode"] == 'position' or self.cfg["env"]["command_mode"] == 'target_position':
                    hand_dof_props['driveMode'][dof_index] = gymapi.DOF_MODE_POS
                elif self.cfg["env"]["command_mode"] == 'velocity':
                    hand_dof_props['driveMode'][dof_index] = gymapi.DOF_MODE_VEL
                elif self.cfg["env"]["command_mode"] == 'effort':
                    hand_dof_props['driveMode'][dof_index] = gymapi.DOF_MODE_EFFORT

                if self.rand_pd_gain_noise:
                    hand_dof_props['stiffness'][dof_index] = float(self._robot_dof_gains["p_gains"][dof_index]) * \
                        np.random.uniform(low=1.0-self.p_gain_noise, 
                                          high=1.0+self.p_gain_noise)
                    hand_dof_props['damping'][dof_index] = float(self._robot_dof_gains["d_gains"][dof_index]) * \
                        np.random.uniform(low=1.0-self.d_gain_noise, 
                                          high=1.0+self.d_gain_noise)
                else:
                    hand_dof_props['stiffness'][dof_index] = float(self._robot_dof_gains["p_gains"][dof_index])
                    hand_dof_props['damping'][dof_index] = float(self._robot_dof_gains["d_gains"][dof_index])

            # Manually compute and apply torque even in position mode
            # (as done in Trifinger paper).
            else:
                hand_dof_props['driveMode'][dof_index] = gymapi.DOF_MODE_EFFORT
                hand_dof_props['stiffness'][dof_index] = 0.0
                hand_dof_props['damping'][dof_index] = 0.0

            hand_dof_props['effort'][dof_index] = self._robot_dof_properties["max_torque_Nm"]
            hand_dof_props['velocity'][dof_index] = self._robot_dof_properties["max_velocity_radps"]
            hand_dof_props['friction'][dof_index] = self._robot_dof_properties["friction"][dof_index]
            hand_dof_props['armature'][dof_index] = self._robot_dof_properties["armature"][dof_index]
            hand_dof_props['lower'][dof_index] = float(self._robot_limits["joint_pos"].low[dof_index])
            hand_dof_props['upper'][dof_index] = float(self._robot_limits["joint_pos"].high[dof_index])

            # Set dof child link masses
            hand_body_props[self.joint_link_idx[dof_index]].mass = self._robot_dof_properties['masses'][dof_index]

        self.gym.set_actor_dof_properties(env_ptr, handle, hand_dof_props)
        self.gym.set_actor_rigid_body_properties(env_ptr, handle, hand_body_props)

        self.gym.end_aggregate(env_ptr)

        return handle

    def _create_obj_actor(self, env_ptr):

        init_obj_pose = gymapi.Transform()
        init_obj_pose.p = gymapi.Vec3(*self.default_obj_pos)
        init_obj_pose.r = gymapi.Quat(*self.default_obj_orn)

        handle = self.gym.create_actor(
            env_ptr,
            self.obj_asset,
            init_obj_pose,
            "object",
            -1,
            -1
        )
        
        # Choose object properties
        mass, obj_com, self.obj_scale = self._choose_env_obj_prop()
        
        # set properties of the object
        env_obj_mass = []
        env_obj_com = []
        obj_props = self.gym.get_actor_rigid_body_properties(env_ptr, handle)
        for p in obj_props:
            p.mass = mass
            p.inertia.x = gymapi.Vec3(0.001, 0.0, 0.0)
            p.inertia.y = gymapi.Vec3(0.0, 0.001, 0.0)
            p.inertia.z = gymapi.Vec3(0.0, 0.0, 0.001)
            p.com.x, p.com.y, p.com.z = obj_com
            env_obj_mass.append(mass)
            env_obj_com.append(obj_com)
        self.gym.set_actor_rigid_body_properties(env_ptr, handle, obj_props)

        # set scale of the object 
        env_obj_scale = []
        if self.randomize and self.rand_obj_scale: 
            self.gym.set_actor_scale(env_ptr, handle, self.obj_scale)
        env_obj_scale.append(self.obj_scale)

        # set color of object
        if not self.use_obj_urdf:
            self.gym.set_rigid_body_color(
                env_ptr,
                handle,
                0,
                gymapi.MESH_VISUAL,
                self.env_obj_color
            )

        obj_body_name = self.gym.get_actor_rigid_body_names(env_ptr, handle)
        self.obj_body_idx = self.gym.find_actor_rigid_body_index(env_ptr, handle, obj_body_name[0], gymapi.DOMAIN_ENV)

        return handle, env_obj_mass, env_obj_com, env_obj_scale

    def _create_goal_actor(self, env_ptr):
        init_goal_pose = gymapi.Transform()
        init_goal_pose.p = gymapi.Vec3(*self.default_goal_pos)
        init_goal_pose.r = gymapi.Quat(*self.default_goal_orn)
        handle = self.gym.create_actor(
            env_ptr,
            self.goal_asset,
            init_goal_pose,
            "goal",
            0,
            0
        )

        # set goal scale
        if self.randomize and self.rand_obj_scale:
            self.gym.set_actor_scale(env_ptr, handle, self.obj_scale)

        # set color of object
        if not self.use_obj_urdf:
            self.gym.set_rigid_body_color(
                env_ptr,
                handle,
                0,
                gymapi.MESH_VISUAL,
                self.env_obj_color
            )

        return handle
    
    def _create_camera(self, env_ptr):

        camera_handle = self.gym.create_camera_sensor(env_ptr, self.camera_props)
        self.gym.set_camera_location(camera_handle, env_ptr, self.local_cam_pos, self.local_cam_target)

        return camera_handle
    
    def get_camera_images(self):

        if self.vision_modality == 'rgb':
            self.rbga_tensors = torch.stack(self.camera_tensors, dim=0)
        elif self.vision_modality in ['depth', 'point_cloud']:
            self.depth_tensors = torch.stack(self.camera_tensors, dim=0)
        else:
            msg = f"Invalid vision modality specified. Input: {self.vision_modality} not in ['rgb', 'depth', 'point_cloud']."
            raise ValueError(msg)

    def _setup_contact_tracking(self):

        hand_body_names = self.gym.get_asset_rigid_body_names(self.hand_asset)
        tip_body_names = [name for name in hand_body_names if "digitac_tip" in name]
        non_tip_body_names = [name for name in hand_body_names if "digitac_tip" not in name]
        # tip_body_names = [name for name in hand_body_names if "target" in name]
        # non_tip_body_names = [name for name in hand_body_names if "target" not in name]
        self.tip_body_idxs = [
            self.gym.find_asset_rigid_body_index(self.hand_asset, name) for name in tip_body_names
        ]
        self.non_tip_body_idxs = [
            self.gym.find_asset_rigid_body_index(self.hand_asset, name) for name in non_tip_body_names
        ]
        self.thumb_tip_name_idx = tip_body_names.index('digitac_tip_link_15')
        self.index_tip_name_idx = tip_body_names.index('digitac_tip_link_3')
        self.middle_tip_name_idx = tip_body_names.index('digitac_tip_link_7')
        self.pinky_tip_name_idx = tip_body_names.index('digitac_tip_link_11')
        self.n_tips = self._dims.NumFingers.value
        self.n_non_tip_links = len(self.non_tip_body_idxs)

        # add ft sensors to fingertips
        if self.contact_sensor_modality == 'ft_sensor':
            sensor_pose = gymapi.Transform()

            for idx in self.tip_body_idxs:
                sensor_options = gymapi.ForceSensorProperties()
                sensor_options.enable_forward_dynamics_forces = False  # for example gravity
                sensor_options.enable_constraint_solver_forces = True  # for example contacts
                sensor_options.use_world_frame = True
                self.gym.create_asset_force_sensor(self.hand_asset, idx, sensor_pose, sensor_options)

        # rich contacts
        self.contact_positions = torch.zeros(
                (self.num_envs, self.n_tips, self._dims.PosDim.value), dtype=torch.float, device=self.device)
        self.contact_normals = torch.zeros(
                (self.num_envs, self.n_tips, self._dims.VecDim.value), dtype=torch.float, device=self.device)
        self.contact_force_mags = torch.zeros(
                (self.num_envs, self.n_tips, 1), dtype=torch.float, device=self.device)
        self.contact_positions_worldframe = torch.zeros_like(self.contact_positions)
        self.contact_positions_tcpframe = torch.zeros_like(self.contact_positions)
        self.sim_contact_pose_limits = torch.ones(
            self.n_tips, self._dims.ContactPoseDim.value, dtype=torch.float, device=self.device) * 60/180 * torch.pi
        self.contact_pose_range_sim = torch.deg2rad(to_torch([self.contact_pose_range_sim], dtype=torch.float, device=self.device))
        self.contact_pose_range_real = torch.deg2rad(to_torch([self.contact_pose_range_real], dtype=torch.float, device=self.device))
        self.contact_force_mag_range_sim = to_torch([self.contact_force_mag_range_sim], dtype=torch.float, device=self.device)
        self.contact_force_mag_range_real = to_torch([self.contact_force_mag_range_real], dtype=torch.float, device=self.device)
        self.contact_threshold_limit = 0.25

        self.contact_geom = get_sphere_geom(rad=0.01, color=(1, 1, 1))

    def _setup_fingertip_tracking(self):

        # hand_body_names = self.gym.get_actor_rigid_body_names(env, hand_actor_handle)
        hand_body_names = self.gym.get_asset_rigid_body_names(self.hand_asset)
        tcp_body_names = [name for name in hand_body_names if "tcp" in name]
        self.fingertip_tcp_body_idxs = [
            self.gym.find_asset_rigid_body_index(self.hand_asset, name) for name in tcp_body_names
        ]
        self.fingertip_pos_handframe = torch.zeros(
            (self.num_envs, self._dims.NumFingers.value, self._dims.PosDim.value), dtype=torch.float, device=self.device)
        self.fingertip_orn_handframe = torch.zeros(
            (self.num_envs, self._dims.NumFingers.value, self._dims.OrnDim.value), dtype=torch.float, device=self.device)

    def get_fingertip_contacts(self):
        '''
        Return:
            net_tip_contact_forces:     3D net contact force at each fingetip
            net_tip_contact_force_mags: Contact force magnitude at each fingertip
            tip_object_contacts:        a list of bool for each fingertip signifying if finger tip 
                                        is in contact with the object
            n_tip_contacts:             number of tips in contact with the object 
            n_non_tip_contacts:         number of non-tip links in contact with the object
        '''

        # get envs where obj is contacted
        bool_obj_contacts = torch.where(
            torch.count_nonzero(self.contact_force_tensor[:, self.obj_body_idx, :], dim=1) > 0,
            torch.ones(size=(self.num_envs,), device=self.device),
            torch.zeros(size=(self.num_envs,), device=self.device),
        )

        # get envs where tips are contacted
        net_tip_contact_forces = self.contact_force_tensor[:, self.tip_body_idxs, :]
        net_tip_contact_force_mags = torch.norm(net_tip_contact_forces, p=2, dim=-1)
        # bool_tip_contacts = torch.where(
        #     torch.count_nonzero(net_tip_contact_forces, dim=2) > 0,
        #     torch.ones(size=(self.num_envs, self.n_tips), device=self.device),
        #     torch.zeros(size=(self.num_envs, self.n_tips), device=self.device),
        # )
        bool_tip_contacts = torch.where(
            net_tip_contact_force_mags > self.contact_threshold_limit,
            torch.ones(size=(self.num_envs, self.n_tips), device=self.device),
            torch.zeros(size=(self.num_envs, self.n_tips), device=self.device),
        )

        # get all the contacted links that are not the tip
        net_non_tip_contact_forces = self.contact_force_tensor[:, self.non_tip_body_idxs, :]
        bool_non_tip_contacts = torch.where(
            torch.count_nonzero(net_non_tip_contact_forces, dim=2) > 0,
            torch.ones(size=(self.num_envs, self.n_non_tip_links), device=self.device),
            torch.zeros(size=(self.num_envs, self.n_non_tip_links), device=self.device),
        )
        n_non_tip_contacts = torch.sum(bool_non_tip_contacts, dim=1)

        # repeat for n_tips shape=(n_envs, n_tips)
        onehot_obj_contacts = bool_obj_contacts.unsqueeze(1).repeat(1, self.n_tips)

        # get envs where object and tips are contacted
        tip_object_contacts = torch.where(
            onehot_obj_contacts > 0,
            bool_tip_contacts,
            torch.zeros(size=(self.num_envs, self.n_tips), device=self.device)
        )
        n_tip_contacts = torch.sum(bool_tip_contacts, dim=1)

        return net_tip_contact_forces, net_tip_contact_force_mags, tip_object_contacts, n_tip_contacts, n_non_tip_contacts

    def get_rich_fingertip_contacts(self):
        """
        Contact Properties
            'env0', 'env1',
            'body0', 'body1',
            'localPos0', 'localPos1',
            'minDist',
            'initialOverlap',
            'normal',
            'offset0', 'offset1',
            'lambda',
            'lambdaFriction',
            'friction',
            'torsionFriction',
            'rollingFriction'
        """
        if self.device != 'cpu':
            raise ValueError("Rich contacts not available with GPU pipeline.")

        # iterate through environment to pull all contact info
        for i in range(self.num_envs):
            contacts = self.gym.get_env_rigid_contacts(self.envs[i])

            # print('')
            # print(contacts['lambda'])
            # print(contacts['friction'])
            # print(contacts['lambdaFriction'])
            # print(contacts['torsionFriction'])
            # print(contacts['rollingFriction'])

            # accumulate all contacts within an environment
            for j, tip_body_idx in enumerate(self.tip_body_idxs):
                tip_contacts = contacts[np.where(
                    (contacts['body0'] == self.obj_body_idx)
                    & (contacts['body1'] == tip_body_idx)
                )]
                self.contact_positions[i, j, :] = to_torch([
                    tip_contacts['localPos1']['x'].mean() if len(tip_contacts['localPos1']['x']) > 0 else 0.0,
                    tip_contacts['localPos1']['y'].mean() if len(tip_contacts['localPos1']['y']) > 0 else 0.0,
                    tip_contacts['localPos1']['z'].mean() if len(tip_contacts['localPos1']['z']) > 0 else 0.0
                ], device=self.device)
                self.contact_normals[i, j, :] = to_torch([
                    tip_contacts['normal']['x'].mean() if len(tip_contacts['normal']['x']) > 0 else 0.0,
                    tip_contacts['normal']['y'].mean() if len(tip_contacts['normal']['y']) > 0 else 0.0,
                    tip_contacts['normal']['z'].mean() if len(tip_contacts['normal']['z']) > 0 else 0.0
                ], device=self.device)
                self.contact_force_mags[i, j, :] = to_torch([
                    tip_contacts['lambda'].mean() if len(tip_contacts['lambda']) > 0 else 0.0
                ], device=self.device)

    def pre_physics_step(self, actions):
        """Apply the actions to the environment (eg by setting torques, position targets).

        Args:
            actions: the actions to apply
        """
        self.apply_resets()
        self.apply_actions(actions)
        self.apply_forces()
        self.store_prev_states()

    def post_physics_step(self):
        """Compute reward and observations, reset any environments that require it."""

        self.progress_buf += 1
        self.randomize_buf += 1
        self.total_steps += 1
        self.total_env_steps += self.num_envs
        self.current_iteration = self.total_env_steps
        
        self.refresh_tensors()
        if self.enable_vision_camera:
            self.gym.start_access_image_tensors(self.sim)
        self.compute_observations()
        self.align_variables()
        # self.compute_reward_and_termination()
        self.compute_reward()
        self.post_process_observations()
        self.fill_buffers()
        self.norm_obs_state_buffer()
        if self.enable_vision_camera:
            self.gym.end_access_image_tensors(self.sim)
        
        # Zero reset buf after compute observation
        at_reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.at_reset_buf[at_reset_env_ids] = 0

        if self.viewer and self.debug_viz:
            self.visualise_features()
            
            if self.enable_vision_camera:
                self.view_camera_images()

    def refresh_tensors(self):
        """
        Refresh all state tensors.
        """
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        if self.contact_sensor_modality == 'ft_sensor':
            self.gym.refresh_force_sensor_tensor(self.sim)

        if self.enable_dof_force_sensors:
            self.gym.refresh_dof_force_tensor(self.sim)

        if self.enable_vision_camera:
            self.gym.render_all_camera_sensors(self.sim)

    def standard_fill_buffer(self, buf, buf_cfg):
        """
        Fill observation buffer with observations shared across different tasks.
        """

        start_offset, end_offset = 0, 0

        # joint position
        if buf_cfg["joint_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointPositionDim.value
            buf[:, start_offset:end_offset] = self.hand_joint_pos 

        # joint velocity
        if buf_cfg["joint_vel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointVelocityDim.value
            buf[:, start_offset:end_offset] = self.hand_joint_vel

        # joint dof force
        if buf_cfg["joint_eff"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointTorqueDim.value
            buf[:, start_offset:end_offset] = self.dof_force_tensor

        # fingertip positions
        if buf_cfg["fingertip_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingertipPosDim.value
            # buf[:, start_offset:end_offset] = self.fingertip_pos.reshape(
            #     self.num_envs, self._dims.FingertipPosDim.value)
            buf[:, start_offset:end_offset] = self.fingertip_pos_handframe.reshape(self.num_envs, self._dims.FingertipPosDim.value)

        # fingertip orn
        if buf_cfg["fingertip_orn"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingertipOrnDim.value
            # buf[:, start_offset:end_offset] = self.fingertip_orn.reshape(
            #     self.num_envs, self._dims.FingertipOrnDim.value)
            buf[:, start_offset:end_offset] = self.fingertip_orn_handframe.reshape(self.num_envs, self._dims.FingertipOrnDim.value)
        
        # latest actions
        if buf_cfg["latest_action"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ActionDim.value
            buf[:, start_offset:end_offset] = self.action_buf

        # previous actions
        if buf_cfg["prev_action"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ActionDim.value
            buf[:, start_offset:end_offset] = self.prev_action_buf

        # target joint position
        if buf_cfg["target_joint_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.JointPositionDim.value
            buf[:, start_offset:end_offset] = self.target_dof_pos

        # Base hand orientation 
        if buf_cfg["hand_orn"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.OrnDim.value
            buf[:, start_offset:end_offset] = self.base_hand_orn

        # boolean tips in contacts
        if buf_cfg["bool_tip_contacts"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.NumFingers.value
            buf[:, start_offset:end_offset] = self.tip_object_contacts

        # tip contact forces
        if buf_cfg["net_tip_contact_forces"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactForceDim.value
            buf[:, start_offset:end_offset] = self.net_tip_contact_forces.reshape(
                self.num_envs, self._dims.FingerContactForceDim.value)
            
        # tip contact force mags
        if buf_cfg["net_tip_contact_force_mags"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.NumFingers.value
            buf[:, start_offset:end_offset] = self.net_tip_contact_force_mags.reshape(
                self.num_envs, self._dims.NumFingers.value)
            
        # tip contact forces (ft sensors enabled)
        if buf_cfg["ft_sensor_contact_forces"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactForceDim.value
            buf[:, start_offset:end_offset] = self.force_sensor_tensor[:, :, 0:3].reshape(
                self.num_envs, self._dims.FingerContactForceDim.value)

        # tip contact torques (ft sensors enabled)
        if buf_cfg["ft_sensor_contact_torques"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactTorqueDim.value
            buf[:, start_offset:end_offset] = self.force_sensor_tensor[:, :, 3:6].reshape(
                self.num_envs, self._dims.FingerContactTorqueDim.value)

        # tip contact positions (rich contacts enabled)
        if buf_cfg["tip_contact_positions"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingertipPosDim.value
            buf[:, start_offset:end_offset] = self.contact_positions.reshape(
                self.num_envs, self._dims.FingertipPosDim.value)

        # tip contact normals (rich contacts enabled)
        if buf_cfg["tip_contact_normals"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactForceDim.value
            buf[:, start_offset:end_offset] = self.contact_normals.reshape(
                self.num_envs, self._dims.FingerContactForceDim.value)

        # tip contact force magnitudes (rich contacts enabled)
        if buf_cfg["tip_contact_force_mags"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.NumFingers.value
            buf[:, start_offset:end_offset] = self.contact_force_mags.reshape(
                self.num_envs, self._dims.NumFingers.value)
        
        # tip contact pose (rich contacts enabled)
        if buf_cfg["tip_contact_pose"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactPoseDim.value
            # buf[:, start_offset:end_offset] = self.tip_contact_pose.reshape(
            #     self.num_envs, self._dims.FingerContactPoseDim.value)        
            buf[:, start_offset:end_offset] = self.tip_contact_force_pose.reshape(
                self.num_envs, self._dims.FingerContactPoseDim.value) 
            
        # tip contact pose low dimensional (rich contacts enabled)
        if buf_cfg["tip_contact_pose_low_dim"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactPoseDim.value     
            buf[:, start_offset:end_offset] = self.tip_contact_force_pose_low_dim.reshape(
                self.num_envs, self._dims.FingerContactPoseDim.value) 
            
        # tip contact pose bins (rich contacts enabled)
        if buf_cfg["tip_contact_pose_bins"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.FingerContactPoseBinDim.value     
            buf[:, start_offset:end_offset] = self.tip_contact_force_pose_bins.reshape(
                self.num_envs, self._dims.FingerContactPoseBinDim.value) 
        
        # object position
        if buf_cfg["object_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            # buf[:, start_offset:end_offset] = self.obj_base_pos
            buf[:, start_offset:end_offset] = self.obj_pos_handframe

        # object orientation
        if buf_cfg["object_orn"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.OrnDim.value
            # buf[:, start_offset:end_offset] = self.obj_base_orn
            buf[:, start_offset:end_offset] = self.obj_orn_handframe

        # object keypoints
        if buf_cfg["object_kps"]:
            rel_kp_pos = self.obj_kp_positions_centered.reshape(self.num_envs,
                                                                self._dims.KeypointPosDim.value)
            start_offset = end_offset
            end_offset = start_offset + self._dims.KeypointPosDim.value
            buf[:, start_offset:end_offset] = rel_kp_pos

        # object linear velocity
        if buf_cfg["object_linvel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.LinearVelocityDim.value
            # buf[:, start_offset:end_offset] = self.obj_base_linvel
            buf[:, start_offset:end_offset] = self.obj_linvel_handframe

        # object angular velocity
        if buf_cfg["object_angvel"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.AngularVelocityDim.value
            # buf[:, start_offset:end_offset] = self.obj_base_angvel
            buf[:, start_offset:end_offset] = self.obj_angvel_handframe

        # object gravity vector
        if buf_cfg["object_forces"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ForceDim.value
            # buf[:, start_offset:end_offset] = self.obj_force_vector
            buf[:, start_offset:end_offset] = self.obj_force_vector_handframe

        # object masses
        if buf_cfg["object_masses"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.MassDim.value
            buf[:, start_offset:end_offset] = self.applied_obj_masses

        # Object dimensions 
        if buf_cfg["object_dims"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ObjDimDim.value
            buf[:, start_offset:end_offset] = self.obj_dims

        # Object scale
        if buf_cfg["object_scales"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.ObjScaleDim.value
            buf[:, start_offset:end_offset] = self.obj_scales

        # Object center of mass
        if buf_cfg["object_com"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            buf[:, start_offset:end_offset] = self.obj_com

        # goal position
        if buf_cfg["goal_pos"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.PosDim.value
            # buf[:, start_offset:end_offset] = self.goal_base_pos
            buf[:, start_offset:end_offset] = self.goal_pos_handframe

        # goal orientation
        if buf_cfg["goal_orn"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.OrnDim.value
            # buf[:, start_offset:end_offset] = self.goal_base_orn
            buf[:, start_offset:end_offset] = self.goal_orn_handframe

        # goal keypoints
        if buf_cfg["goal_kps"]:

            rel_goal_pos = self.goal_kp_positions_centered.reshape(self.num_envs,
                                                                    self._dims.KeypointPosDim.value)
            start_offset = end_offset
            end_offset = start_offset + self._dims.KeypointPosDim.value
            buf[:, start_offset:end_offset] = rel_goal_pos

        # active quat between goal and object
        if buf_cfg["active_quat"]:
            start_offset = end_offset
            end_offset = start_offset + self._dims.OrnDim.value
            buf[:, start_offset:end_offset] = self.active_quat

        return start_offset, end_offset
    
    def fill_vision_buffer(self):
        '''
        Fill in image based buffers
        '''
        if not self.enable_vision_camera:
            return

        if self.vision_modality == 'rgb':
            # Transpose the image channel to the first channel
            self.vision_obs_buf = self.rbga_tensors[..., :3].transpose(1, -1)

        elif self.vision_modality == 'depth':
            # Transpose the image channel to the first channel
            self.vision_obs_buf = self.depth_tensors.unsqueeze(1)

        elif self.vision_modality == 'point_cloud': 
            pass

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
        if "tip_contact_pose_low_dim" in buf_cfg.keys() and buf_cfg["tip_contact_pose_low_dim"]:
            buf_size += self._dims.FingerContactPoseDim.value
        if "tip_contact_pose_bins" in buf_cfg.keys() and buf_cfg["tip_contact_pose_bins"]:
            buf_size += self._dims.FingerContactPoseBinDim.value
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

    def norm_obs_state_buffer(self):
        """
        Normalise the observation and state buffer
        """
        if self.cfg["normalize_obs"]:
            # for normal obs
            self.obs_buf = scale_transform(
                self.obs_buf,
                lower=self._observations_scale.low,
                upper=self._observations_scale.high
            )
            # for asymmetric obs
            if self.cfg["asymmetric_obs"]:
                self.states_buf = scale_transform(
                    self.states_buf,
                    lower=self._states_scale.low,
                    upper=self._states_scale.high
                )

            # for priviliged obs
            if self.cfg["priv_obs"]:
                self.priv_obs_buf = scale_transform(
                    self.priv_obs_buf,
                    lower=self._priv_obs_scale.low,
                    upper=self._priv_obs_scale.high
                )

            # for history obs
            if self.cfg["history_obs"]: # Set to true in task cfg
                # Normalise the latest timestep obs for non reset envs
                non_reset_env_ids = torch.eq(self.at_reset_buf, 0).nonzero(as_tuple=False).squeeze(-1)
                self.history_obs_buf[non_reset_env_ids, -1:, :] = scale_transform(
                    self.history_obs_buf[non_reset_env_ids, -1:, :],
                    lower=self._history_obs_scale.low,
                    upper=self._history_obs_scale.high
                )

                # Normalise all history for reset envs
                reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
                self.history_obs_buf[reset_env_ids] = scale_transform(
                    self.history_obs_buf[reset_env_ids],
                    lower=self._history_obs_scale.low,
                    upper=self._history_obs_scale.high
                )
    def post_process_observations(self):
        """
        Apply any post processing to the obs after computing the reward and before filling in the buffers 
        """

        # Apply smoothing for net contact forces
        self.net_tip_contact_forces = self.contact_force_ema * self.net_tip_contact_forces + (1-self.contact_force_ema) * self.prev_net_tip_contact_forces
        self.prev_net_tip_contact_forces = self.net_tip_contact_forces

        self.net_tip_contact_force_mags = torch.norm(self.net_tip_contact_forces, p=2, dim=-1)
        self.bool_tip_contacts = torch.where(
                self.net_tip_contact_force_mags > self.contact_threshold_limit,
                torch.ones(size=(self.num_envs, self.n_tips), device=self.device),
                torch.zeros(size=(self.num_envs, self.n_tips), device=self.device),
            )
        
        # Apply sim to real contact scaling
        self.tip_contact_force_pose = saturate(self.tip_contact_force_pose,
                                               lower=-self.contact_pose_range_sim,
                                               upper=self.contact_pose_range_sim)
        self.tip_contact_force_pose = scale_new_range(self.tip_contact_force_pose,
                                                      min1=-self.contact_pose_range_sim,
                                                      max1=self.contact_pose_range_sim,
                                                      min2=-self.contact_pose_range_real,
                                                      max2=self.contact_pose_range_real)
        
        self.net_tip_contact_force_mags = saturate(self.net_tip_contact_force_mags,
                                               lower=-self.contact_force_mag_range_sim,
                                               upper=self.contact_force_mag_range_sim)
        self.net_tip_contact_force_mags = scale_new_range(self.net_tip_contact_force_mags,
                                                      min1=to_torch([0], dtype=torch.float, device=self.device),
                                                      max1=self.contact_force_mag_range_sim,
                                                      min2=to_torch([0], dtype=torch.float, device=self.device),
                                                      max2=self.contact_force_mag_range_real)

        # ----------------- Add Domain randomisation -----------------------
        start_offset, end_offset = 0, 0
        noise = torch_rand_float(-1.0, 1.0, (self.num_envs, sum([self._dims.JointPositionDim.value,
                                                                     self._dims.FingertipPosDim.value,
                                                                     self._dims.FingertipOrnDim.value,
                                                                     self._dims.FingerContactPoseDim.value])), device=self.device)
        
        # Apply domain randomisation to joint pos
        end_offset = start_offset + self._dims.JointPositionDim.value
        self.hand_joint_pos += self.rand_joint_noise * noise[:, start_offset: end_offset]

        # Appled domain randomisation to fingertip obs
        start_offset = end_offset
        end_offset = start_offset + self._dims.FingertipPosDim.value
        self.fingertip_pos_handframe += self.rand_fingertip_pos_noise * noise[:, start_offset: end_offset].reshape(self.num_envs, 
                                                                                                                   self._dims.NumFingers.value, 
                                                                                                                   self._dims.PosDim.value)
        
        start_offset = end_offset
        end_offset = start_offset + self._dims.FingertipOrnDim.value
        self.fingertip_orn_handframe += self.rand_fingertip_orn_noise * noise[:, start_offset: end_offset].reshape(self.num_envs, 
                                                                                                                   self._dims.NumFingers.value, 
                                                                                                                   self._dims.OrnDim.value)

        # Add domain randomisation to contact pose and saturate to real world limits
        start_offset = end_offset
        end_offset = start_offset + self._dims.FingerContactPoseDim.value
        self.tip_contact_force_pose +=  self.rand_contact_pose_noise * noise[:, start_offset: end_offset].reshape(self.num_envs,
                                                                                                                  self._dims.NumFingers.value,
                                                                                                                  self._dims.ContactPoseDim.value)        
        if self.contact_sensor_modality == 'rich_cpu':
            self.tip_contact_pose += self.rand_contact_pose_noise * noise[:, start_offset: end_offset].reshape(self.num_envs,
                                                                                                               self._dims.NumFingers.value,
                                                                                                               self._dims.ContactPoseDim.value)

    def fill_buffers(self):
        """
        Fill observation and state buffers
        """
        self.fill_observation_buffer()
        self.fill_states_buffer()
        self.fill_priv_obs_buffer()
        self.fill_history_obs_buffer()
        self.fill_vision_buffer()

    def store_prev_states(self):
        """
        Store previous states and obs before simulation steps
        """
        self.prev_obj_pos = self.root_state_tensor[self.obj_indices, 0:3].clone()
        self.prev_obj_orn = self.canonicalise_quat(self.root_state_tensor[self.obj_indices, 3:7].clone())
        self.prev_dof_pos = self.dof_pos.clone()

    def reset_hand(self, env_ids_for_reset):
        """
        Reset joint positions on hand, randomisation limits handled in init_joint_mins/maxs.
        """
        num_envs_to_reset = len(env_ids_for_reset)

        if self.cfg["env"]["use_cached_grasps"] and hasattr(self, 'sampled_pose_idx'):
            # randomly select from loaded grasps
            if (self.rand_obj_dim and self.use_dim_list) or (self.use_obj_urdf and self.rand_obj_urdf):
                obj_ids_for_reset = self.obj_ids[env_ids_for_reset]
                target_dof_pos = self.loaded_grasping_states[obj_ids_for_reset, self.sampled_pose_idx].clone()[:, :self._dims.JointPositionDim.value]
            else:
                target_dof_pos = self.loaded_grasping_states[self.sampled_pose_idx].clone()[:, :self._dims.JointPositionDim.value]
            # print('Hand joints environment 0, ', target_dof_pos[0])
        else:
            # add randomisation to the joint poses
            if self.randomize and self.rand_hand_joints:
                # sample uniform random from (0, 1)
                rand_stddev = torch_rand_float(0.0, 1.0, (num_envs_to_reset, self.n_hand_dofs), device=self.device)

                # add noise to DOF positions
                delta_max = self._robot_limits["joint_pos"].rand_uplim - self._robot_limits["joint_pos"].default
                delta_min = self._robot_limits["joint_pos"].rand_lolim - self._robot_limits["joint_pos"].default
                target_dof_pos = self._robot_limits["joint_pos"].default + \
                    delta_min + (delta_max - delta_min) * rand_stddev
            else:
                target_dof_pos = self._robot_limits["joint_pos"].default

        # set random hand orientation
        if self.rand_hand_orn:
            rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids_for_reset), 2), device=self.device)
            self.base_hand_pos[env_ids_for_reset, :] = self.default_hand_pos.repeat((num_envs_to_reset, 1))
            self.base_hand_orn[env_ids_for_reset, :] = randomize_rotation(
                        rand_floats[:, 0],
                        rand_floats[:, 1],
                        self.x_unit_tensor[env_ids_for_reset],
                        self.y_unit_tensor[env_ids_for_reset]
                    )
        else:
            self.base_hand_pos[env_ids_for_reset, :] = self.default_hand_pos.repeat((num_envs_to_reset, 1))
            self.base_hand_orn[env_ids_for_reset, :] = self.default_hand_orn.repeat((num_envs_to_reset, 1))

        # get default velocity and effort
        target_dof_vel = self._robot_limits["joint_vel"].default
        target_dof_eff = self._robot_limits["joint_eff"].default

        self.target_dof_pos[env_ids_for_reset, :self.n_hand_dofs] = target_dof_pos
        self.target_dof_vel[env_ids_for_reset, :self.n_hand_dofs] = target_dof_vel
        self.target_dof_eff[env_ids_for_reset, :self.n_hand_dofs] = target_dof_eff

        self.init_dof_pos[env_ids_for_reset, :self.n_hand_dofs] = target_dof_pos
        self.init_dof_vel[env_ids_for_reset, :self.n_hand_dofs] = target_dof_vel
        self.init_dof_eff[env_ids_for_reset, :self.n_hand_dofs] = target_dof_eff

        # Set hand orientation 
        self.root_state_tensor[self.hand_indices[env_ids_for_reset], 0:3] = self.base_hand_pos[env_ids_for_reset].clone()
        self.root_state_tensor[self.hand_indices[env_ids_for_reset], 3:7] = self.base_hand_orn[env_ids_for_reset].clone()

        # reset robot fingertips state history
        for idx in range(1, self._state_history_len):
            self._hand_joint_pos_history[idx][env_ids_for_reset] = 0.0
            self._hand_joint_vel_history[idx][env_ids_for_reset] = 0.0

        # fill first sample from buffer to allow for deltas on next step
        self._hand_joint_pos_history[0][env_ids_for_reset, :] = target_dof_pos
        self._hand_joint_vel_history[0][env_ids_for_reset, :] = target_dof_vel

        # set DOF states to those reset
        hand_ids_int32 = self.hand_indices[env_ids_for_reset].to(torch.int32)

        # Reset hand control parameters
        if self.rand_pd_gain_noise and not self.use_sim_pd_control:
            self.p_gains[env_ids_for_reset] = to_torch(self._robot_dof_gains["p_gains"], dtype=torch.float, device=self.device).repeat(num_envs_to_reset, 1) + \
                torch_rand_float(-self.p_gain_noise, self.p_gain_noise, (num_envs_to_reset, self.num_actions), device=self.device)
            self.d_gains[env_ids_for_reset] = to_torch(self._robot_dof_gains["d_gains"], dtype=torch.float, device=self.device) +\
                torch_rand_float(-self.d_gain_noise, self.d_gain_noise, (num_envs_to_reset, self.num_actions), device=self.device)
            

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
        self.prev_dof_pos[env_ids_for_reset, :] = target_dof_pos
        self.dof_vel[env_ids_for_reset, :] = target_dof_vel
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(hand_ids_int32),
            num_envs_to_reset
        )

    def reset_object(self, env_ids_for_reset):
        """
        Reset the pose of the object.
        """

        num_envs_to_reset = len(env_ids_for_reset)

        if self.cfg["env"]["use_cached_grasps"] and hasattr(self, 'sampled_pose_idx'):
            # randomly select from loaded grasps
            if (self.rand_obj_dim and self.use_dim_list) or (self.use_obj_urdf and self.rand_obj_urdf):
                obj_dims_ids_for_reset = self.obj_ids[env_ids_for_reset]
                object_pose = self.loaded_grasping_states[obj_dims_ids_for_reset, self.sampled_pose_idx].clone(
                )[:, self._dims.JointPositionDim.value:self._dims.JointPositionDim.value+self._dims.PoseDim.value]
            else:
                object_pose = self.loaded_grasping_states[self.sampled_pose_idx].clone(
                )[:, self._dims.JointPositionDim.value:self._dims.JointPositionDim.value+self._dims.PoseDim.value]

            obj_pos_handframe = object_pose[:, 0:3]
            obj_orn_handframe = object_pose[:, 3:7]

            obj_pos_worldframe = self.frame_to_world_pos(obj_pos_handframe, self.base_hand_pos[env_ids_for_reset], self.base_hand_orn[env_ids_for_reset])
            obj_orn_worldframe = self.frame_to_world_orn(obj_orn_handframe, self.base_hand_orn[env_ids_for_reset])
            
            self.init_obj_pos[env_ids_for_reset, :] = obj_pos_worldframe
            self.init_obj_orn[env_ids_for_reset, :] = obj_orn_worldframe

            # print('Obj pos environment 0, ', obj_pos_handframe[0], obj_orn_worldframe[0])

        else:

            # set obj pos and vel to default
            if self.randomize and self.rand_obj_init_pos:
                min_rand_range = to_torch(self._object_properties["object_pos_init"].rand_llim, dtype=torch.float, device=self.device)
                max_rand_range = to_torch(self._object_properties["object_pos_init"].rand_ulim, dtype=torch.float, device=self.device)
                rand_obj_pos_handframe = rand_between_range(min_range=min_rand_range,
                                                            max_range=max_rand_range,
                                                            shape=(num_envs_to_reset, self._dims.PosDim.value),
                                                            device=self.device)
                self.init_obj_pos[env_ids_for_reset, :] = self.frame_to_world_pos(rand_obj_pos_handframe, 
                                                                                  self.base_hand_pos[env_ids_for_reset], 
                                                                                  self.base_hand_orn[env_ids_for_reset])

            else:
                self.init_obj_pos[env_ids_for_reset, :] = self.default_obj_pos.repeat((num_envs_to_reset, 1))

            # randomise object rotation using rotaion about x and y axis 
            if self.randomize and self.rand_obj_init_orn:
                rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids_for_reset), 2), device=self.device)
                self.init_obj_orn[env_ids_for_reset, :] = randomize_rotation(
                    rand_floats[:, 0],
                    rand_floats[:, 1],
                    self.x_unit_tensor[env_ids_for_reset],
                    self.y_unit_tensor[env_ids_for_reset]
                )
            else:
                self.init_obj_orn[env_ids_for_reset, :] = to_torch(self.default_obj_orn, dtype=torch.float,
                                      device=self.device).repeat((num_envs_to_reset, 1))
            
        object_linvel = to_torch(self.default_obj_linvel, dtype=torch.float,
                                 device=self.device).repeat((num_envs_to_reset, 1))
        object_angvel = to_torch(self.default_obj_angvel, dtype=torch.float,
                                 device=self.device).repeat((num_envs_to_reset, 1))

        self.root_state_tensor[self.obj_indices[env_ids_for_reset], 0:3] = self.init_obj_pos[env_ids_for_reset, :].clone()
        self.root_state_tensor[self.obj_indices[env_ids_for_reset], 3:7] = self.init_obj_orn[env_ids_for_reset, :].clone()
        self.root_state_tensor[self.obj_indices[env_ids_for_reset], 7:10] = object_linvel
        self.root_state_tensor[self.obj_indices[env_ids_for_reset], 10:13] = object_angvel

        # Save previous obj states 
        self.prev_obj_pos[env_ids_for_reset, :] = self.init_obj_pos[env_ids_for_reset, :].clone()
        self.prev_obj_orn[env_ids_for_reset, :] = self.init_obj_orn[env_ids_for_reset, :].clone()

        # fill first sample from buffer to allow for deltas on next step
        self._object_base_pos_history[0][env_ids_for_reset, :] = self.init_obj_pos[env_ids_for_reset, :].clone()
        self._object_base_orn_history[0][env_ids_for_reset, :] = self.init_obj_orn[env_ids_for_reset, :].clone()

        # reset the remaining object state history
        for idx in range(1, self._state_history_len):
            self._object_base_pos_history[idx][env_ids_for_reset] = 0.0
            self._object_base_orn_history[idx][env_ids_for_reset] = 0.0

        # # Randomise obj mass during reset (uncomment to use but this slows down simulation by a lot)
        # if self.randomize and self.rand_obj_mass:
        #     for env_id in env_ids_for_reset:
        #         env = self.envs[env_id]
        #         handle = self.gym.find_actor_handle(env, 'object')
        #         prop = self.gym.get_actor_rigid_body_properties(env, handle)
        #         for p in prop:
        #             mass = np.random.uniform(low=self._object_properties["object_mass"].rand_llim, 
        #                                      high=self._object_properties["object_mass"].rand_ulim)
        #             p.mass = mass
        #         self.gym.set_actor_rigid_body_properties(env, handle, prop)
        #         self.obj_masses[env_id] = torch.tensor([mass], dtype=torch.float, device=self.device)

    def reset_target_pose(self, goal_env_ids_for_reset):
        """
        Reset target pose of the object.
        """
        pass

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

        # randomly select from loaded grasps
        if self.cfg["env"]["use_cached_grasps"]:
            self.sampled_pose_idx = np.random.randint(self.max_cached_grasp_size, size=len(env_ids_for_reset))

        actor_root_state_reset_indices = []

        # nothing to reset
        if len(env_ids_for_reset) == 0 and len(goal_env_ids_for_reset) == 0:
            return None

        # reset goals
        if len(goal_env_ids_for_reset) > 0:
            self.reset_target_pose(goal_env_ids_for_reset)
            actor_root_state_reset_indices.append(self.goal_indices[goal_env_ids_for_reset])

        # reset envs
        if len(env_ids_for_reset) > 0:
            self.reset_object(env_ids_for_reset)
            self.reset_hand(env_ids_for_reset)
            self.reset_target_pose(env_ids_for_reset)
            actor_root_state_reset_indices.append(self.obj_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.goal_indices[env_ids_for_reset])
            actor_root_state_reset_indices.append(self.hand_indices[env_ids_for_reset])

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
        self.reset_buf[env_ids_for_reset] = 0
        self.successes[env_ids_for_reset] = 0
        self.rotation_counts[env_ids_for_reset] = 0
        self.at_reset_buf[env_ids_for_reset] = 1
        self.prev_net_tip_contact_forces[env_ids_for_reset] = 0.0

    def apply_actions(self, actions):
        """
        Setting of input actions into simulator before performing the physics simulation step.
        Actions are in action_buf variable.
        """
        # zero/positive/negative actions for debugging
        # actions = torch.zeros_like(self.action_buf)
        # actions = torch.ones_like(self.action_buf)
        # actions = torch.ones_like(self.action_buf) * -1

        if self.rand_actions_noise:
            actions += self.rand_actions_noise_scale * torch_rand_float(-1.0, 1.0, (self.num_envs, self._dims.ActionDim.value), device=self.device)
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        if self.use_sim_pd_control:
            self.apply_actions_sim_pd(actions)
        else:
            self.apply_actions_custom_pd(actions)

    def apply_actions_sim_pd(self, actions):
        """
        Use IsaacGym PD controller for applying actions.
        """

        if self.cfg["env"]["command_mode"] == 'position':

            # increment actions in buffer with new actions
            scaled_actions = actions.clone().to(self.device) * self.actions_scale
            self.action_buf = self.actions_ema * scaled_actions + \
                (1-self.actions_ema) * self.prev_action_buf
            # self.action_buf = self.prev_action_buf + 1 / 24 * scaled_actions
            self.prev_action_buf = self.action_buf.clone()

            # limit to max change per step
            self.action_buf = torch.clamp(
                self.action_buf,
                -self._robot_dof_properties["max_position_delta_rad"],
                self._robot_dof_properties["max_position_delta_rad"]
            )

            # set new target position
            self.target_dof_pos += self.action_buf

            applied_target_dof_pos = self.target_dof_pos.clone()

            # if self.rand_actions_noise:
            #     applied_target_dof_pos += self.rand_actions_noise_scale * torch_rand_float(-1.0, 1.0, (self.num_envs, self._dims.ActionDim.value), device=self.device)
            #     applied_target_dof_pos = saturate(
            #         applied_target_dof_pos,
            #         lower=self._robot_limits['joint_pos'].low,
            #         upper=self._robot_limits['joint_pos'].high
            #     )

            # send target position to sim
            self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(applied_target_dof_pos))

        elif self.cfg["env"]["command_mode"] == 'velocity':

            # increment actions in buffer with new actions
            scaled_actions = actions.clone().to(self.device) * self.actions_scale
            self.action_buf = self.actions_ema * scaled_actions + \
                (1-self.actions_ema) * self.prev_action_buf
            self.prev_action_buf = self.action_buf.clone()

            # limit to max change per step
            self.action_buf = torch.clamp(
                self.action_buf,
                -self._robot_dof_properties["max_velocity_radps"],
                self._robot_dof_properties["max_velocity_radps"]
            )

            # set new target velocity
            self.target_dof_vel += self.action_buf

            # limit new target velocity within limits
            self.target_dof_vel = saturate(
                self.target_dof_vel,
                lower=self._robot_limits['joint_vel'].low,
                upper=self._robot_limits['joint_vel'].high
            )

            # send target velocity to sim
            self.gym.set_dof_velocity_target_tensor(self.sim, gymtorch.unwrap_tensor(self.target_dof_vel))

        # compute command on the basis of mode selected
        elif self.cfg["env"]["command_mode"] == 'torque':

            # set new target effort
            self.target_dof_eff = actions.clone().to(self.device) * self.actions_scale

            # limit new target velocity within joint limits
            self.target_dof_eff = saturate(
                self.target_dof_eff,
                lower=self._robot_limits["joint_eff"].low,
                upper=self._robot_limits["joint_eff"].high
            )

            # set computed torques to simulator buffer.
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.target_dof_eff))
        
        # Set target position directly to replay a trajectory
        elif self.cfg["env"]["command_mode"] == 'target_position':

            self.target_dof_pos = saturate(
                actions.clone().to(self.device) ,
                lower=self._robot_limits['joint_pos'].low,
                upper=self._robot_limits['joint_pos'].high
            )
            
            self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.target_dof_pos))

        else:
            msg = f"Invalid command mode. Input: {self.cfg['env']['command_mode']} not in ['position', 'velocity', 'torque']."
            raise ValueError(msg)

    def apply_actions_custom_pd(self, actions):
        """
        Use custom PD controller for applying actions.
        """
        if self.cfg["env"]["command_mode"] == 'position':

            # increment actions in buffer with new actions
            scaled_actions = actions.clone().to(self.device) * self.actions_scale
            self.action_buf = self.actions_ema * scaled_actions + \
                (1-self.actions_ema) * self.prev_action_buf
            self.prev_action_buf = self.action_buf.clone()

            # limit to max change per step
            self.action_buf = torch.clamp(
                self.action_buf,
                -self._robot_dof_properties["max_position_delta_rad"],
                self._robot_dof_properties["max_position_delta_rad"]
            )

            # set new target position
            self.target_dof_pos += self.action_buf

            # limit new target position within joint limits
            self.target_dof_pos = saturate(
                self.target_dof_pos,
                lower=self._robot_limits['joint_pos'].low,
                upper=self._robot_limits['joint_pos'].high
            )

            # compute torque to apply
            # TODO: perhaps change error to shortest angular distance withing limts
            error = self.target_dof_pos - self.dof_pos
            self.target_dof_eff = self.p_gains * error
            # Use sim dof vel
            self.target_dof_eff -= self.d_gains * self.dof_vel
            # Hora dof vel
            # dof_vel = (self.dof_pos - self.prev_dof_pos) / self.dt
            # self.target_dof_eff -= self.d_gains * dof_vel

        elif self.cfg["env"]["command_mode"] == 'velocity':

            # increment actions in buffer with new actions
            scaled_actions = actions.clone().to(self.device) * self.actions_scale
            self.action_buf = self.actions_ema * scaled_actions + \
                (1-self.actions_ema) * self.prev_action_buf
            self.prev_action_buf = self.action_buf.clone()

            # limit to max change per step
            self.action_buf = torch.clamp(
                self.action_buf,
                -self._robot_dof_properties["max_velocity_radps"],
                self._robot_dof_properties["max_velocity_radps"]
            )

            # set new target velocity
            self.target_dof_vel += self.action_buf

            # limit new target velocity within limits
            self.target_dof_vel = saturate(
                self.target_dof_vel,
                lower=self._robot_limits['joint_vel'].low,
                upper=self._robot_limits['joint_vel'].high
            )

            # compute torque to apply
            error = self.target_dof_vel - self.dof_vel
            self.target_dof_eff = self.d_gains * error

        elif self.cfg["env"]["command_mode"] == 'torque':
            # set new target effort
            self.target_dof_eff = actions.clone().to(self.device) * self.actions_scale

        elif self.cfg["env"]["command_mode"] == 'target_position':

            # limit new target position within joint limits
            self.target_dof_pos = saturate(
                actions.clone().to(self.device),
                lower=self._robot_limits['joint_pos'].low,
                upper=self._robot_limits['joint_pos'].high
            )

            # compute torque to apply
            # TODO: perhaps change error to shortest angular distance withing limts
            error = self.target_dof_pos - self.dof_pos
            self.target_dof_eff = self.p_gains * error
            self.target_dof_eff -= self.d_gains * self.dof_vel

        else:
            msg = f"Invalid command mode. Input: {self.cfg['env']['command_mode']} not in ['position', 'velocity', 'torque']."
            raise ValueError(msg)

        # apply clamping of computed torque to actuator limits
        self.target_dof_eff = saturate(
            self.target_dof_eff,
            lower=self._robot_limits["joint_eff"].low,
            upper=self._robot_limits["joint_eff"].high
        )

        # set computed torques to simulator buffer.
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.target_dof_eff))

    def apply_forces(self):
        '''
        Apply forces on the environment
        '''
        pass    

    def canonicalise_quat(self, quat):
        canon_quat = quat_unit(quat)
        canon_quat[torch.where(canon_quat[..., 3] < 0)] *= -1
        return canon_quat
    
    def world_to_frame_pos(self, pos, frame_pos, frame_orn): 
        '''
        Convert world frame position frame to a local frame
        '''
        pos_handframe = -quat_rotate_inverse(frame_orn, frame_pos) + \
                    quat_rotate_inverse(frame_orn, pos)
        
        return pos_handframe

    def world_to_frame_orn(self, orn, frame_orn):
        '''
        Convert world frame orientation frame to local frame
        '''
        orn_handframe = quat_mul(quat_conjugate(frame_orn), orn)

        return orn_handframe

    def frame_to_world_pos(self, pos, frame_pos, frame_orn):
        '''
        Convert local frame position to world frame
        '''
        pos_worldframe = frame_pos + quat_rotate(frame_orn, pos)

        return pos_worldframe
    
    def frame_to_world_orn(self, orn, frame_orn):
        '''
        Convert local frame orientation to world frame
        '''
        orn_worldframe = quat_mul(frame_orn, orn)

        return orn_worldframe

    def compute_observations(self):

        # get which tips are in contact
        if self.contact_sensor_modality == 'rich_cpu':
            self.get_rich_fingertip_contacts()

        (self.net_tip_contact_forces,
         self.net_tip_contact_force_mags,
         self.tip_object_contacts,
         self.n_tip_contacts,
         self.n_non_tip_contacts) = self.get_fingertip_contacts()
                
        # get if the thumb tip is in contact
        self.thumb_tip_contacts = self.tip_object_contacts[:, self.thumb_tip_name_idx]
        self.index_tip_contacts = self.tip_object_contacts[:, self.index_tip_name_idx]
        self.middle_tip_contacts = self.tip_object_contacts[:, self.middle_tip_name_idx]
        self.pinky_tip_contacts = self.tip_object_contacts[:, self.pinky_tip_name_idx]
        
        # get tcp positions
        fingertip_states = self.rigid_body_tensor[:, self.fingertip_tcp_body_idxs, :]
        self.fingertip_pos = fingertip_states[..., 0:3]
        self.fingertip_orn = self.canonicalise_quat(fingertip_states[..., 3:7])
        self.fingertip_linvel = fingertip_states[..., 7:10]
        self.fingertip_angvel = fingertip_states[..., 10:13]

        for i in range(self._dims.NumFingers.value):

            # Get net tip forces in tcp frame
            self.net_tip_contact_forces[:, i] = quat_rotate_inverse(self.fingertip_orn[:, i], self.net_tip_contact_forces[:, i])

            # Get fingertip in hand frame
            self.fingertip_pos_handframe[:, i] = -quat_rotate_inverse(self.base_hand_orn, self.base_hand_pos) + \
                    quat_rotate_inverse(self.base_hand_orn, self.fingertip_pos[:, i])
            self.fingertip_orn_handframe[:, i] = self.canonicalise_quat(quat_mul(quat_conjugate(self.base_hand_orn), self.fingertip_orn[:, i]))

            # Get contact information in world and tcp frame
            if self.contact_sensor_modality == 'rich_cpu':
                tip_body_states = self.rigid_body_tensor[:, self.tip_body_idxs, :]
                tip_body_pos = tip_body_states[..., 0:3]
                tip_body_orn = self.canonicalise_quat(tip_body_states[..., 3:7])

                self.contact_positions_worldframe[:, i] = tip_body_pos[:, i] + \
                    quat_rotate(tip_body_orn[:, i], self.contact_positions[:, i])
                self.contact_positions_worldframe = torch.where(
                    self.contact_positions == 0.0,
                    self.fingertip_pos,
                    self.contact_positions_worldframe,
                )
                self.contact_positions_tcpframe[:, i] = -quat_rotate_inverse(self.fingertip_orn[:, i], self.fingertip_pos[:, i]) + \
                    quat_rotate_inverse(self.fingertip_orn[:, i], self.contact_positions_worldframe[:, i])
                
        # Calculate spherical coordinates of contact force, theta and phi 
        tip_force_tcpframe = -self.net_tip_contact_forces.clone()
        contact_force_r = torch.norm(tip_force_tcpframe, p=2, dim=-1)
        contact_force_theta = torch.where(
            contact_force_r < self.contact_threshold_limit,
            torch.zeros_like(contact_force_r),
            torch.atan2(tip_force_tcpframe[:, :, 1], tip_force_tcpframe[:, :, 0]) - torch.pi/2
        ).unsqueeze(-1)
        contact_force_phi = torch.where(
            contact_force_r < self.contact_threshold_limit,
            torch.zeros_like(contact_force_r),
            torch.acos(tip_force_tcpframe[:, :, 2] / contact_force_r)- torch.pi/2
        ).unsqueeze(-1) 
        self.tip_contact_force_pose = torch.cat([contact_force_theta, contact_force_phi], dim=-1)
        self.tip_contact_force_pose = saturate(
                self.tip_contact_force_pose,
                lower=-self.sim_contact_pose_limits,
                upper=self.sim_contact_pose_limits
            ) # saturate contact pose observation before computing rewards
        
        # ------------ compute low dimentional tactile pose obesrvation from theta and phi ---------
        self.tip_contact_force_pose_low_dim = torch.where(
                self.tip_contact_force_pose > 0.0,
                torch.ones_like(self.tip_contact_force_pose),
                torch.zeros_like(self.tip_contact_force_pose),
            )
        self.tip_contact_force_pose_low_dim = torch.where(
                self.tip_contact_force_pose < 0.0,
                -torch.ones_like(self.tip_contact_force_pose),
                self.tip_contact_force_pose_low_dim,
            )
        contact_mask = self.tip_object_contacts.unsqueeze(-1).repeat(1, 1, self._dims.ContactPoseDim.value)
        self.tip_contact_force_pose_low_dim = torch.where(
                contact_mask > 0.0,
                self.tip_contact_force_pose_low_dim,
                torch.zeros_like(self.tip_contact_force_pose_low_dim),
            )

        # Low dimensional tactile pose obesrvation using rotation, split into 8 bins
        contact_force_rot = torch.where(
            contact_force_r < self.contact_threshold_limit,
            torch.zeros_like(contact_force_r),
            torch.atan2(tip_force_tcpframe[:, :, 0], tip_force_tcpframe[:, :, 2]) + torch.pi
        ).unsqueeze(-1).repeat((1, 1, self._dims.ContactPoseBinDim.value))
        
        total_bins = 8
        bin_lower = 0.0
        self.tip_contact_force_pose_bins = torch.zeros(
                (self.num_envs, self.n_tips, self._dims.ContactPoseBinDim.value), dtype=torch.float, device=self.device)
        for n_bin in range(total_bins):
            bin_upper = bin_lower + 2*np.pi/total_bins
            bin_id = torch.zeros(total_bins, device=self.device)
            bin_id[n_bin] = 1.0
            self.tip_contact_force_pose_bins = torch.where(
                ((bin_lower < contact_force_rot) & (contact_force_rot <= bin_upper)),
                bin_id.repeat((self.num_envs, self.n_tips, 1)),
                self.tip_contact_force_pose_bins
            )
            bin_lower = bin_upper

        # compute tip contacts less than contact_pose_range_sim
        good_contact_pose = torch.abs(self.tip_contact_force_pose) < self.contact_pose_range_sim
        tip_good_contacts = torch.all(good_contact_pose, dim=-1) * self.tip_object_contacts
        self.n_good_contacts = torch.sum(tip_good_contacts, dim=-1)

        # print('Contact pose ', torch.rad2deg(self.tip_contact_force_pose[0]))
        # print('Net tip contact force, ', self.net_tip_contact_forces[0])

        # Calculate contact pose using sphereical coordinates
        if self.contact_sensor_modality == 'rich_cpu':
            contact_r = torch.norm(self.contact_positions_tcpframe, p=2, dim=-1)
            contact_theta = torch.where(
                contact_r < 0.001,
                torch.zeros_like(contact_r),
                torch.atan2(self.contact_positions_tcpframe[:, :, 1], self.contact_positions_tcpframe[:, :, 0]) - torch.pi/2
            ).unsqueeze(-1)
            contact_phi = torch.where(
                contact_r < 0.001,
                torch.zeros_like(contact_r),
                torch.acos(self.contact_positions_tcpframe[:, :, 2] / contact_r) - torch.pi/2
            ).unsqueeze(-1) 
            self.tip_contact_pose = torch.cat([contact_theta, contact_phi], dim=-1)

            # print('Contact pose, ', torch.rad2deg(self.tip_contact_pose[0]))
            # print('Contact pose, ', torch.rad2deg(self.tip_contact_pose[0][0]), \
            #     'Contact force pose: ', torch.rad2deg(self.tip_contact_force_pose[0][0]))

            # different spherical coodinates
            # contact_rot = torch.where(
            #     contact_r < 0.001,
            #     torch.zeros_like(contact_r),
            #     torch.atan2(self.contact_positions_tcpframe[:, :, 0], self.contact_positions_tcpframe[:, :, 2]) + torch.pi
            # ).unsqueeze(-1)
            # print('Contact rotation, ', torch.rad2deg(contact_rot[0]), \
            #       'Contact force rotation: ', torch.rad2deg(contact_force_rot[0]))

        # self.fingertip_pos  = self.fingertip_pos.reshape(self.num_envs, self._dims.FingertipPosDim.value)
                
        # get hand joint pos and vel
        self.hand_joint_pos = self.dof_pos[:, :] if self.dof_pos[:, :].shape[0] == 1 else self.dof_pos[:, :].squeeze()
        self.hand_joint_vel = self.dof_vel[:, :] if self.dof_vel[:, :].shape[0] == 1 else self.dof_vel[:, :].squeeze()

        # use position deltas instead of velocity tensor
        # self.hand_joint_vel = self._hand_joint_pos_history[0] - self._hand_joint_pos_history[1]
        # self.hand_joint_acc = self._hand_joint_vel_history[0] - self._hand_joint_vel_history[1]

        # get object pose / vel
        self.obj_base_pos = self.root_state_tensor[self.obj_indices, 0:3]
        self.obj_base_orn = self.canonicalise_quat(self.root_state_tensor[self.obj_indices, 3:7])
        self.obj_pos_handframe = self.world_to_frame_pos(self.obj_base_pos, self.base_hand_pos, self.base_hand_orn)
        self.obj_orn_handframe = self.canonicalise_quat(self.world_to_frame_orn(self.obj_base_orn, self.base_hand_orn))
        
        # Get desired obj displacement in world frame
        self.obj_displacement_tensor = self.frame_to_world_pos(self.default_obj_pos_handframe, self.base_hand_pos, self.base_hand_orn)

        self.obj_pos_centered = self.obj_base_pos - self.obj_displacement_tensor
        self.delta_obj_orn = self.canonicalise_quat(quat_mul(self.obj_base_orn, quat_conjugate(self.prev_obj_orn)))
        self.obj_base_linvel = self.root_state_tensor[self.obj_indices, 7:10]
        self.obj_base_angvel = self.root_state_tensor[self.obj_indices, 10:13]

        self.obj_linvel_handframe = quat_rotate_inverse(
            self.base_hand_orn, self.obj_base_linvel
            )
        self.obj_angvel_handframe = quat_rotate_inverse(
            self.base_hand_orn, self.obj_base_angvel
            )

        # Contact vector pose using object center to finger tip (not as accurate as using force vector)
        # contact_vector = self.obj_base_pos.unsqueeze(1).repeat(1, self._dims.NumFingers.value, 1) - self.fingertip_pos
        # contact_vector_r = torch.norm(contact_vector, p=2, dim=-1)
        # contact_vector_theta = torch.where(
        #     contact_force_r < 0.001,
        #     torch.zeros_like(contact_vector_r),
        #     torch.atan2(contact_vector[:, :, 1], contact_vector[:, :, 0]) - torch.pi/2
        # ).unsqueeze(-1)
        # contact_vector_phi = torch.where(
        #     contact_force_r < 0.001,
        #     torch.zeros_like(contact_force_r),
        #     torch.acos(contact_vector[:, :, 2] / contact_vector_r)- torch.pi/2
        # ).unsqueeze(-1) 
        # self.tip_contact_vector_pose = torch.cat([contact_vector_theta, 
        #                                           contact_vector_phi], dim=-1).reshape(self.num_envs, self._dims.FingerContactPoseDim.value)        
        # print('Contact pose, ', torch.rad2deg(self.tip_contact_pose[0][4:6]), \
        #       'Contact force pose: ', torch.rad2deg(self.tip_contact_force_pose[0][4:6]), \
        #        'Contact vector pose: ', torch.rad2deg(self.tip_contact_vector_pose[0][4:6]) )
        
        # # Improvised contact pose gpu
        # self.tip_contact_pose_gpu = torch.cat([contact_vector_theta, 
        #                                        contact_force_phi], dim=-1).reshape(self.num_envs, self._dims.FingerContactPoseDim.value)  

        # print('Contact pose CPU: ', torch.rad2deg(self.tip_contact_pose[0][4:6]), \
        #       'Contact pose GPU: ', torch.rad2deg(self.tip_contact_pose_gpu[0][4:6]) )

        # get goal pose
        self.goal_base_pos = self.root_state_tensor[self.goal_indices, 0:3]
        self.goal_pos_centered = self.goal_base_pos - self.goal_displacement_tensor 
        self.goal_base_orn = self.canonicalise_quat(self.root_state_tensor[self.goal_indices, 3:7])

        self.centered_goal_pos = self.goal_pos_centered - self.pivot_point_pos_offset

        self.goal_pos_handframe = self.world_to_frame_pos(self.goal_base_pos, self.base_hand_pos, self.base_hand_orn)
        self.goal_orn_handframe = self.canonicalise_quat(self.world_to_frame_orn(self.goal_base_orn, self.base_hand_orn))

        # relative goal pose w.r.t. obj pose
        self.active_pos = self.obj_pos_centered - self.goal_pos_centered
        self.active_quat = self.canonicalise_quat(quat_mul(self.obj_base_orn, quat_conjugate(self.goal_base_orn)))

        # update the current keypoint positions
        for i in range(self.n_keypoints):
            self.obj_kp_positions[:, i, :] = self.obj_base_pos + \
                quat_rotate(self.obj_base_orn, self.kp_basis_vecs[i].repeat(self.num_envs, 1) * self.kp_dist)
            self.goal_kp_positions[:, i, :] = self.goal_base_pos + \
                quat_rotate(self.goal_base_orn, self.kp_basis_vecs[i].repeat(self.num_envs, 1) * self.kp_dist)
            
        self.obj_kp_positions_centered = self.obj_kp_positions - self.obj_displacement_tensor.unsqueeze(1).repeat(1, self.n_keypoints, 1)
        self.goal_kp_positions_centered = self.goal_kp_positions - self.goal_displacement_tensor
        self.active_kp = self.obj_kp_positions_centered - self.goal_kp_positions_centered

        # append observations to history stack
        self._hand_joint_pos_history.appendleft(self.hand_joint_pos.clone())
        self._hand_joint_vel_history.appendleft(self.hand_joint_vel.clone())
        self._object_base_pos_history.appendleft(self.obj_base_pos.clone())
        self._object_base_orn_history.appendleft(self.obj_base_orn.clone())

        # Object force direction vector observations (either applied force or gravity)
        self.obj_force_vector = self.current_force_apply_axis.clone()
        self.obj_force_vector_handframe = quat_rotate_inverse(
            self.base_hand_orn, self.obj_force_vector
            )
        # self.obj_force_vector = self.current_force_apply_axis.clone() * self.obj_masses * self.force_scale * 10

        # Get camera images
        if self.enable_vision_camera:
            self.get_camera_images()

        # if any(self.tip_object_contacts[0]):
        #     print("tip_contacted with n: ", self.tip_object_contacts[0])

        # if self.n_non_tip_contacts[0] > 0:
        #     print("Non tip_contacted with : ", self.n_non_tip_contacts[0])

        self.success_bonus, self.early_reset_penalty_value = compute_success_bonus_fall_penalty(
            rew_buf=self.rew_buf,
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            axis_deviat_reset_dist=self.cfg["env"]["axis_deviat_reset_dist"],
            success_tolerance=self.cfg["env"]["success_tolerance"],
            obj_kps=self.obj_kp_positions_centered,
            goal_kps=self.goal_kp_positions_centered,
            reach_goal_bonus=self.cfg["env"]["reach_goal_bonus"],
            early_reset_penalty=self.cfg["env"]["early_reset_penalty"],
            target_pivot_axel=self.pivot_axel_worldframe,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
            n_tip_contacts=self.n_tip_contacts,
            )
        
        self.failures = get_failures(
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            axis_deviat_reset_dist=self.cfg["env"]["axis_deviat_reset_dist"],
            obj_kps=self.obj_kp_positions_centered,
            goal_kps=self.goal_kp_positions_centered,
            target_pivot_axel=self.pivot_axel_worldframe,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
            n_tip_contacts=self.n_tip_contacts,
        )
        self.current_step = self.progress_buf
        self.task_score = compute_success_cons_scalar(
            reset_buf=self.reset_buf,
            progress_buf=self.progress_buf,
            reset_goal_buf=self.reset_goal_buf,
            successes=self.successes,
            consecutive_successes=self.consecutive_successes,
            max_episode_length=self.cfg["env"]["episode_length"],
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            axis_deviat_reset_dist=self.cfg["env"]["axis_deviat_reset_dist"],
            success_tolerance=self.cfg["env"]["success_tolerance"],
            # success_tolerance=success_tolerance,
            av_factor=self.cfg["env"]["av_factor"],
            obj_kps=self.obj_kp_positions_centered,
            goal_kps=self.goal_kp_positions_centered,
            n_tip_contacts=self.n_tip_contacts,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
            target_pivot_axel=self.pivot_axel_worldframe,
        )

    def view_camera_images(self):
        # Only viewing the camera for one env (0th)
        if self.vision_modality == 'rgb':
            torch_rgba_tensor = self.rbga_tensors[0].clone()
            camera_rbg_image = torch_rgba_tensor.cpu().numpy()
            render_array = cv2.cvtColor(camera_rbg_image.astype(np.uint8), cv2.COLOR_BGR2RGB)
        elif self.vision_modality in ['depth', 'point_cloud']:
            torch_depth_tensor = self.depth_tensors[0].clone()
            
            # Scale and normalise to show on screen
            min_depth, max_depth = -0.5, 0
            torch_depth_tensor = torch.clamp(torch_depth_tensor, min_depth, max_depth)
            torch_depth_tensor = scale_new_range(torch_depth_tensor, 
                                                min1=to_torch([min_depth], dtype=torch.float),
                                                max1=to_torch([max_depth], dtype=torch.float),
                                                min2=to_torch([0], dtype=torch.float),
                                                max2=to_torch([256], dtype=torch.float))
            
            camera_depth_image = torch_depth_tensor.cpu().numpy()
            render_array = cv2.cvtColor(camera_depth_image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        else:
            msg = f"Invalid vision modality specified. Input: {self.vision_modality} not in ['rgb', 'depth', 'point_cloud']."
            raise ValueError(msg)

        cv2.imshow(self.window_name, render_array)
        if cv2.waitKey(1) & 0xFF == 27:
            cv2.destroyWindow(self.window_name)

        return render_array
    
    def draw_axis(self, p1, axis, env_id, color, line=0.2):
            
        p1_vec = gymapi.Vec3(
            p1[0],
            p1[1],
            p1[2]
        )

        p2 = p1 + axis  * line
        p2_vec = gymapi.Vec3(
            p2[0],
            p2[1],
            p2[2],
        )

        gymutil.draw_line(
            p1_vec,
            p2_vec,
            color,
            self.gym,
            self.viewer,
            self.envs[env_id],
        )

    def visualise_features(self):

        self.gym.clear_lines(self.viewer)

        for i in range(self.num_envs):

            # draw rich contacts
            if self.contact_sensor_modality == 'rich_cpu' and self.device == 'cpu':

                contact_pose = gymapi.Transform()
                contact_pose.r = gymapi.Quat(0, 0, 0, 1)

                rigid_body_poses = self.gym.get_actor_rigid_body_states(
                    self.envs[i],
                    self.hand_actor_handles[i],
                    gymapi.STATE_POS
                )['pose']

                for j in range(self.n_tips):

                    # get contact positions
                    contact_position = gymapi.Vec3(
                        self.contact_positions[i, j, 0],
                        self.contact_positions[i, j, 1],
                        self.contact_positions[i, j, 2]
                    )
                    contact_normal = gymapi.Vec3(
                        self.contact_normals[i, j, 0],
                        self.contact_normals[i, j, 1],
                        self.contact_normals[i, j, 2]
                    )
                    # transform with tip pose
                    # tip_pose = gymapi.Transform.from_buffer(rigid_body_poses[self.tip_body_idxs[j]])
                    # contact_pose.p = tip_pose.transform_point(contact_position)

                    # Debug: check contact position tcp frame calculations
                    contact_position = gymapi.Vec3(
                        self.contact_positions_tcpframe[i, j, 0],
                        self.contact_positions_tcpframe[i, j, 1],
                        self.contact_positions_tcpframe[i, j, 2]
                    )
                    tcp_pose = gymapi.Transform.from_buffer(rigid_body_poses[self.fingertip_tcp_body_idxs[j]])
                    contact_pose.p = tcp_pose.transform_point(contact_position)

                    # Debug: check contact position world frame calculations
                    contact_pose.p = gymapi.Vec3(
                            self.contact_positions_worldframe[i, j, 0],
                            self.contact_positions_worldframe[i, j, 1],
                            self.contact_positions_worldframe[i, j, 2]
                        )
                    
                    # draw contact position
                    gymutil.draw_lines(
                        self.contact_geom,
                        self.gym,
                        self.viewer,
                        self.envs[i],
                        contact_pose
                    )

                    # draw contact normals
                    gymutil.draw_line(
                        contact_pose.p,
                        contact_pose.p + contact_normal * self.contact_force_mags[i, j],
                        gymapi.Vec3(1.0, 0.0, 0.0),
                        self.gym,
                        self.viewer,
                        self.envs[i],
                    )

            # draw ft sensor contacts
            elif self.contact_sensor_modality == 'ft_sensor' and self.device == 'cpu':

                rigid_body_poses = self.gym.get_actor_rigid_body_states(
                    self.envs[i],
                    self.hand_actor_handles[i],
                    gymapi.STATE_POS
                )['pose']

                for j in range(self.n_tips):
                    tip_pose = gymapi.Transform.from_buffer(rigid_body_poses[self.tip_body_idxs[j]])

                    contact_force = gymapi.Vec3(
                        self.force_sensor_tensor[i, j, 0],
                        self.force_sensor_tensor[i, j, 1],
                        self.force_sensor_tensor[i, j, 2]
                    )

                    gymutil.draw_line(
                        tip_pose.p,
                        tip_pose.p + contact_force,
                        gymapi.Vec3(1.0, 0.0, 0.0),
                        self.gym,
                        self.viewer,
                        self.envs[i],
                    )

            # draw default contacts
            elif self.device == 'cpu':
                contact_color = gymapi.Vec3(1, 0, 0)
                self.gym.draw_env_rigid_contacts(self.viewer, self.envs[i], contact_color, 0.2, True)

            # draw object and goal keypoints
            for j in range(self.n_keypoints):
                pose = gymapi.Transform()

                # visualise object keypoints
                pose.p = gymapi.Vec3(
                    self.obj_kp_positions[i, j, 0],
                    self.obj_kp_positions[i, j, 1],
                    self.obj_kp_positions[i, j, 2]
                )

                pose.r = gymapi.Quat(0, 0, 0, 1)

                gymutil.draw_lines(
                    self.kp_geoms[j],
                    self.gym,
                    self.viewer,
                    self.envs[i],
                    pose
                )

                # visualise goal keypoints
                pose.p = gymapi.Vec3(
                    self.goal_kp_positions[i, j, 0],
                    self.goal_kp_positions[i, j, 1],
                    self.goal_kp_positions[i, j, 2]
                )

                gymutil.draw_lines(
                    self.kp_geoms[j],
                    self.gym,
                    self.viewer,
                    self.envs[i],
                    pose
                )

            # # visualise gravity direction
            obj_goal_pos = to_torch(self.default_goal_pos, dtype=torch.float,device=self.device)
            self.draw_axis(obj_goal_pos, self.current_force_apply_axis[i], i, color=gymapi.Vec3(1.0, 1.0, 1.0))

