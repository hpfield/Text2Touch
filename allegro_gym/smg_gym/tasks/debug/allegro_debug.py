"""
Train:
python train.py task=smg_debug headless=True
"""

import torch
import numpy as np
from isaacgym.torch_utils import to_torch
from isaacgym import gymapi
from isaacgym import gymtorch

from smg_gym.assets import add_assets_path
from smg_gym.tasks.base_allegro import BaseAllegro


class AllegroDebug(BaseAllegro):

    def __init__(
        self,
        cfg,
        sim_device,
        graphics_device_id,
        headless
    ):
        cfg["env"]["numObservations"] = self.calculate_buffer_size(cfg["enabled_obs"])

        if cfg["asymmetric_obs"]:
            cfg["env"]["numStates"] = self.calculate_buffer_size(cfg["enabled_states"])

        if cfg["asymmetric_obs"]:
            cfg["env"]["numStates"] = self.calculate_buffer_size(cfg["enabled_states"])

        if cfg["priv_obs"]:
            cfg["env"]["numPrivObs"] = self.calculate_buffer_size(cfg["enabled_priv_obs"])

        if cfg["history_obs"]:
            cfg["env"]["historyObsSize"] = (cfg["enabled_history_obs"]['history_obs_len'], self.calculate_buffer_size(cfg["enabled_history_obs"]))
            
        cfg["env"]["numActions"] = self._dims.ActionDim.value

        super(AllegroDebug, self).__init__(
            cfg,
            sim_device,
            graphics_device_id,
            headless
        )

        self.gravity_vector = to_torch(self.cfg["rand_params"]["default_force_vector"], 
                                       dtype=torch.float, 
                                       device=self.device).repeat(self.num_envs, self._dims.ActionDim.value, 1)

        # set default joint positions
        # self._robot_limits["joint_pos"].default *= 0.0
        # self._robot_limits["joint_pos"].default = torch.tensor([0.0482,  1.1886,  0.5068, 0.2981,  1.2246,  0.9907,  0.6805, 0.2190,
        #         -0.0530,  0.9571,  0.3619,  0.2413, -0.0964,  1.2997,  0.3909,  0.3454], dtype=torch.float, device=self.device)
        self.link_friction = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)
        self.link_armature = torch.zeros((self.num_envs, self.n_hand_dofs), dtype=torch.float, device=self.device)

    def _setup_obj(self):
        """
        Move obj out of the way and disable collisions/gravity
        """

        asset_root = add_assets_path("object_assets")
        asset_file = f"{self.obj_name}.urdf"
        asset_options = gymapi.AssetOptions()
        asset_options.disable_gravity = True
        asset_options.fix_base_link = True
        asset_options.override_com = True
        asset_options.override_inertia = True
        self.obj_asset, self.obj_dim = self._load_obj_assets(asset_options)

        self.default_obj_pos = (-0.2, -0.06, 0.4)
        # self.default_obj_pos = (0.0, -0.0, 0.38)

        # default_obj_pos_handframe = to_torch((0.15, 0.0, 0.0), dtype=torch.float, device=self.device)
        # self.default_obj_pos = self.frame_to_world_pos(default_obj_pos_handframe.unsqueeze(0),
        #                                                 frame_pos=self.default_hand_pos.unsqueeze(0),
        #                                                 frame_orn=self.default_hand_orn.unsqueeze(0))[0]
        
        self.default_obj_orn = (0.0, 0.0, 0.0, 1.0)
        # self.default_obj_orn = (0, 0.7071068, 0, 0.7071068)
        self.default_obj_linvel = (0.0, 0.0, 0.0)
        self.default_obj_angvel = (0.0, 0.0, 0.1)

        self.default_obj_pos = to_torch(self.default_obj_pos, dtype=torch.float, device=self.device)
        self.default_obj_pos_handframe = self.world_to_frame_pos(self.default_obj_pos.repeat(self.num_envs, 1),
                                                                frame_pos=self.default_hand_pos.repeat(self.num_envs, 1),
                                                                frame_orn=self.default_hand_orn.repeat(self.num_envs, 1))

        # set up init obj info for reference
        self.init_obj_pos = torch.zeros(size=(self.num_envs, 3), dtype=torch.float, device=self.device)
        self.init_obj_orn = torch.zeros(size=(self.num_envs, 4), dtype=torch.float, device=self.device)
        self.prev_obj_pos = torch.zeros(size=(self.num_envs, 3), dtype=torch.float, device=self.device)
        self.prev_obj_orn = torch.zeros(size=(self.num_envs, 4), dtype=torch.float, device=self.device)

    def apply_forces(self):
        '''
        Apply randomisation forces to the env 
        '''

        # Apply constant gravity forces to links connected to a joint
        if self.hand_gravity_forces:
            self.applied_forces[:, self.joint_link_idx, :] = self.gravity_vector * self.link_masses * self.force_scale * 10
            self.gym.apply_rigid_body_force_tensors(self.sim, 
                                            gymtorch.unwrap_tensor(self.applied_forces), 
                                            None, 
                                            gymapi.ENV_SPACE)
            
    def set_hand_properties(self, p_gain_array, d_gain_array, link_mass_array, link_friction_array, link_armature_array):
        '''
        Set the control gains of the hand properties
        '''
        # Set pd gains for Isaacgym PD control
        for i in range(self.num_envs):
            hand_dof_props = self.gym.get_actor_dof_properties(self.envs[i], self.hand_actor_handles[i])
            hand_body_props = self.gym.get_actor_rigid_body_properties(self.envs[i], self.hand_actor_handles[i])
            for dof_index in range(self.n_hand_dofs):
                if self.use_sim_pd_control:
                    hand_dof_props['stiffness'][dof_index] = p_gain_array[i][dof_index]
                    hand_dof_props['damping'][dof_index] = d_gain_array[i][dof_index]

                hand_dof_props['friction'][dof_index] = link_friction_array[i][dof_index]
                hand_dof_props['armature'][dof_index] = link_armature_array[i][dof_index]

                hand_body_props[self.joint_link_idx[dof_index]].mass = link_mass_array[i][dof_index]
                
            self.gym.set_actor_dof_properties(self.envs[i], self.hand_actor_handles[i], hand_dof_props)
            self.gym.set_actor_rigid_body_properties(self.envs[i], self.hand_actor_handles[i], hand_body_props)

        self.p_gains = p_gain_array.clone()
        self.d_gains = d_gain_array.clone()
        self.link_masses = link_mass_array.clone().unsqueeze(-1)
        self.link_friction = link_friction_array.clone()
        self.link_armature = link_armature_array.clone()

        # DO NOT REMOVE - To overcome instabilities of changing mass during runtime
        self.reset()
        self.set_default_hand_orn(self.default_hand_orn.cpu().numpy())

    def get_mass(self):
        mass = []
        for i in range(self.num_envs):
            hand_body_props = self.gym.get_actor_rigid_body_properties(self.envs[i], self.hand_actor_handles[i])
            dof_mass = []
            for dof_index in range(self.n_hand_dofs):
                dof_mass.append(hand_body_props[self.joint_link_idx[dof_index]].mass)
            mass.append(dof_mass)
        return mass
    
    def set_default_hand_orn(self, hand_orn):
        '''
        Set the default hand orn used for reset
        '''

        # Update the init hand orn
        self.default_hand_orn = to_torch(hand_orn, dtype=torch.float, device=self.device)

        # # Update the init obj pos
        # default_obj_pos_handframe = to_torch(self._object_properties["object_pos_init"].default, dtype=torch.float, device=self.device)
        # self.default_obj_pos = self.frame_to_world_pos(default_obj_pos_handframe.unsqueeze(0),
        #                                                 frame_pos=self.default_hand_pos.unsqueeze(0),
        #                                                 frame_orn=self.default_hand_orn.unsqueeze(0))[0]
        # self.default_obj_pos_handframe = default_obj_pos_handframe.repeat(self.num_envs, 1)

        # reset hand for all envs
        # env_ids_for_reset = torch.ones(size=(self.num_envs,), dtype=torch.long, device=self.device).nonzero(as_tuple=False).squeeze(-1)
        # self.reset_hand(env_ids_for_reset)

        self.reset_buf = torch.ones(size=(self.num_envs,), dtype=torch.long, device=self.device)
        self.apply_resets()

    def get_hand_properties(self):
        '''
        Return hand properties
        '''
        return (self.p_gains.clone(), 
                self.d_gains.clone(), 
                self.link_masses.clone(),
                self.link_friction.clone(),
                self.link_armature.clone())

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
        Fill priviliged observation buffer for RMA
        """
        pass

    def fill_history_obs_buffer(self):
        """
        Fill history observation buffer for RMA
        """
        pass

    
    def compute_reward_and_termination(self):
        """
        Calculate the reward and termination (including goal successes) per env.
        """
        pass