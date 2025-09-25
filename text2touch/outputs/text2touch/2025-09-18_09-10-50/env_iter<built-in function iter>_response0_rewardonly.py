@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Dense reward for repositioning and reorienting an object toward a target pose.
    - Encourages reducing the Euclidean distance between object and goal positions.
    - Encourages alignment of object orientation with the goal orientation (if provided).
    - Uses Gaussian-style shaping to produce a smooth reward signal.
    Note: If orientation is not provided in the input poses (i.e., not enough dimensions),
    the orientation term is treated as zero.
    """
    # Position error and distance (assumes shape [N, D] with D >= 3)
    pos_error = object_pos[:, 0:3] - goal_pos[:, 0:3]
    pos_dist = torch.norm(pos_error, p=2, dim=-1)

    # Orientation error (optional): expect quaternion [x, y, z, w] at indices 3:7
    has_quat = (object_pos.size(-1) >= 7) and (goal_pos.size(-1) >= 7)
    orient_angle = torch.zeros_like(pos_dist)
    if has_quat:
        q1 = object_pos[:, 3:7]
        q2 = goal_pos[:, 3:7]
        dot = (q1 * q2).sum(dim=-1)
        dot = torch.clamp(dot, -1.0, 1.0)
        orient_angle = 2.0 * torch.acos(torch.abs(dot))

    # Temperature/scale parameters for the exponential shaping (not inputs)
    pos_sigma = 0.2
    ori_sigma = 0.3

    # Gaussian-like shaping of distance/orientation error
    pos_reward = torch.exp(- (pos_dist ** 2) / (2.0 * pos_sigma ** 2))
    ori_reward = torch.exp(- (orient_angle ** 2) / (2.0 * ori_sigma ** 2))

    total_reward = pos_reward + ori_reward

    rewards = {
        "pos_reward": pos_reward,
        "ori_reward": ori_reward,
        "pos_dist": pos_dist,
        "orient_angle": orient_angle,
        "total_reward": total_reward
    }

    return total_reward, rewards
