class AllegroGaiting(VecTask):
    """Rest of the environment definition omitted."""    

    def compute_observations(self):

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
                
        # get hand joint pos and vel
        self.hand_joint_pos = self.dof_pos[:, :] if self.dof_pos[:, :].shape[0] == 1 else self.dof_pos[:, :].squeeze()
        self.hand_joint_vel = self.dof_vel[:, :] if self.dof_vel[:, :].shape[0] == 1 else self.dof_vel[:, :].squeeze()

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

        # get goal pose
        self.goal_base_pos = self.root_state_tensor[self.goal_indices, 0:3]
        self.goal_pos_centered = self.goal_base_pos - self.goal_displacement_tensor 
        self.goal_base_orn = self.canonicalise_quat(self.root_state_tensor[self.goal_indices, 3:7])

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

        self.success_bonus, self.early_reset_penalty_value = compute_success_bonus_fall_penalty(
            rew_buf=self.rew_buf,
            fall_reset_dist=self.cfg["env"]["fall_reset_dist"],
            axis_deviat_reset_dist=self.cfg["env"]["axis_deviat_reset_dist"],
            success_tolerance=self.cfg["env"]["success_tolerance"],
            obj_kps=self.obj_kps,
            goal_kps=self.goal_kps,
            reach_goal_bonus=self.cfg["env"]["reach_goal_bonus"],
            early_reset_penalty=self.cfg["env"]["early_reset_penalty"],
            target_pivot_axel=self.pivot_axel_worldframe,
            current_pivot_axel=quat_rotate(self.obj_base_orn, self.pivot_axel_objframe),
            n_tip_contacts=self.n_tip_contacts,
            )

        self.fill_observation_buffer()


    def get_fingertip_contacts(self):

        # get envs where obj is contacted
        bool_obj_contacts = torch.where(
            torch.count_nonzero(self.contact_force_tensor[:, self.obj_body_idx, :], dim=1) > 0,
            torch.ones(size=(self.num_envs,), device=self.device),
            torch.zeros(size=(self.num_envs,), device=self.device),
        )

        # get envs where tips are contacted
        net_tip_contact_forces = self.contact_force_tensor[:, self.tip_body_idxs, :]
        net_tip_contact_force_mags = torch.norm(net_tip_contact_forces, p=2, dim=-1)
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
    
    def fill_observation_buffer(self):
        prev_obs_buf = self.obs_buf[:, self.num_obs_per_step:].clone()
        buf = torch.zeros((self.num_envs, self.num_obs_per_step), device=self.device, dtype=torch.float)
        start_offset, end_offset = 0, 0

        # joint position
        start_offset = end_offset
        end_offset = start_offset + self._dims.JointPositionDim.value
        buf[:, start_offset:end_offset] = self.hand_joint_pos 

        # previous actions
        start_offset = end_offset
        end_offset = start_offset + self._dims.ActionDim.value
        buf[:, start_offset:end_offset] = self.prev_action_buf

        # target joint position
        start_offset = end_offset
        end_offset = start_offset + self._dims.JointPositionDim.value
        buf[:, start_offset:end_offset] = self.target_dof_pos

        # Base hand orientation
        start_offset = end_offset
        end_offset = start_offset + self._dims.OrnDim.value
        buf[:, start_offset:end_offset] = self.base_hand_orn

        # boolean tips in contacts
        start_offset = end_offset
        end_offset = start_offset + self._dims.NumFingers.value
        buf[:, start_offset:end_offset] = self.tip_object_contacts

        # object position
        start_offset = end_offset
        end_offset = start_offset + self._dims.PosDim.value
        buf[:, start_offset:end_offset] = self.obj_pos_handframe

        # object orientation
        start_offset = end_offset
        end_offset = start_offset + self._dims.OrnDim.value
        buf[:, start_offset:end_offset] = self.obj_orn_handframe

        # object angular velocity
        start_offset = end_offset
        end_offset = start_offset + self._dims.AngularVelocityDim.value
        buf[:, start_offset:end_offset] = self.obj_angvel_handframe

        # object masses
        start_offset = end_offset
        end_offset = start_offset + self._dims.MassDim.value
        buf[:, start_offset:end_offset] = self.applied_obj_masses

        # Object dimensions
        start_offset = end_offset
        end_offset = start_offset + self._dims.ObjDimDim.value
        buf[:, start_offset:end_offset] = self.obj_dims

        # Object center of mass
        start_offset = end_offset
        end_offset = start_offset + self._dims.PosDim.value
        buf[:, start_offset:end_offset] = self.obj_com

        # goal orientation
        start_offset = end_offset
        end_offset = start_offset + self._dims.OrnDim.value
        buf[:, start_offset:end_offset] = self.goal_orn_handframe

        # target pivot axel
        start_offset = end_offset
        end_offset = start_offset + self._dims.VecDim.value
        buf[:, start_offset:end_offset] = self.pivot_axel_workframe

        # Append to history
        self.obs_buf[:] = torch.cat([prev_obs_buf, buf], dim=1)

        # refill the initialized buffers
        reset_env_ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
        self.obs_buf[reset_env_ids, :] = buf[reset_env_ids].clone().repeat(1, self._num_observation_steps)