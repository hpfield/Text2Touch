@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    device = object_pos.device

    # Position error (distance in 3D)
    pos_error = torch.norm(object_pos[..., 0:3] - goal_pos[..., 0:3], p=2, dim=-1)

    # Determine if orientation is available (last dim >= 7 means [pos(3) + orn(4)])
    last_dim = object_pos.size(-1)
    has_orientation = last_dim >= 7

    if has_orientation:
        # Orientation error using quaternion distance
        q1 = object_pos[..., 3:7]
        q2 = goal_pos[..., 3:7]
        dot = (q1 * q2).sum(dim=-1)
        dot = torch.abs(dot)
        dot = torch.clamp(dot, -1.0, 1.0)
        angle_error = 2.0 * torch.acos(dot)
        ori_reward = torch.exp(-angle_error)
    else:
        angle_error = torch.zeros_like(pos_error)
        ori_reward = torch.zeros_like(pos_error)

    # Positional reward component
    temp_pos = torch.tensor(1.0, device=device)
    pos_reward = torch.exp(-temp_pos * pos_error)

    # Weights for components (constrain total reward to a stable range)
    weight_pos = torch.tensor(0.6, device=device)
    weight_ori = torch.tensor(0.4, device=device)

    total_reward = weight_pos * pos_reward + weight_ori * ori_reward

    rewards = {
        "pos_error": pos_error,
        "angle_error": angle_error,
        "pos_reward": pos_reward,
        "ori_reward": ori_reward,
    }

    return total_reward, rewards
