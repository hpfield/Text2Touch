@torch.jit.script
def compute_reward(active_pos: torch.Tensor, active_quat: torch.Tensor, n_tip_contacts: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for AllegroGaiting task:
    - Encourages repositioning the object to the target (pos/orientation) by rewarding closeness in position and orientation.
    - Encourages detaching and re-grasping by rewarding zero fingertip contacts with the object.
    Inputs:
      - active_pos: difference vector between object pose and goal in some frame (num_envs x 3)
      - active_quat: relative orientation quat between object and goal (num_envs x 4)
      - n_tip_contacts: number of fingertip contacts with the object (num_envs)
    Outputs:
      - reward: per-env scalar reward (num_envs)
      - components: dict of individual reward components
    """
    # Internal temperature parameters (not inputs)
    pos_temp = 0.5
    ori_temp = 0.5
    detach_weight = 0.25

    # Position component: higher reward when closer to target position
    dist = torch.norm(active_pos, p=2, dim=-1)
    pos_reward = torch.exp(-dist / pos_temp)

    # Orientation component: measure closeness to identity orientation from relative quaternion
    q0 = active_quat[:, 0]
    q0_abs = torch.abs(q0)
    q0_abs = torch.clamp(q0_abs, -1.0, 1.0)
    ori_angle = 2.0 * torch.acos(q0_abs)
    ori_reward = torch.exp(-ori_angle / ori_temp)

    # Detach/re-grasp component: reward when there are zero fingertip contacts with the object
    detach_mask = (n_tip_contacts <= 0).to(active_pos.dtype)
    detach_reward = detach_weight * detach_mask

    # Total reward per environment
    reward = pos_reward + ori_reward + detach_reward

    # Build per-component dictionary
    components: Dict[str, torch.Tensor] = {}
    components["pos"] = pos_reward
    components["ori"] = ori_reward
    components["detach"] = detach_reward

    return reward, components
