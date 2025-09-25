@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Compute per-environment reward for object repositioning and reorientation.
    # Assumptions:
    # - object_pos and goal_pos are tensors of shape (N, D).
    # - The first 3 elements are world-position (x, y, z).
    # - If available, the next 4 elements (indices 3:7) are a quaternion (w, x, y, z) representing orientation.

    device = object_pos.device
    N = object_pos.size(0)

    # Position error (L2 distance in 3D)
    pos_diff = object_pos[:, 0:3] - goal_pos[:, 0:3]
    pos_err = torch.sqrt((pos_diff * pos_diff).sum(dim=1))

    # Orientation error (if quaternions are provided)
    ori_err = torch.zeros((N,), device=device)
    if object_pos.size(1) >= 7 and goal_pos.size(1) >= 7:
        q_obj = object_pos[:, 3:7]  # (N, 4)
        q_goal = goal_pos[:, 3:7]   # (N, 4)
        dot = q_obj[:, 0] * q_goal[:, 0] + q_obj[:, 1] * q_goal[:, 1] + \
              q_obj[:, 2] * q_goal[:, 2] + q_obj[:, 3] * q_goal[:, 3]
        dot = torch.clamp(dot, -1.0, 1.0)
        ori_err = 2.0 * torch.acos(torch.abs(dot))

    # Temperature parameters for exponential transformation (internal, not inputs)
    pos_temp = 0.05
    ori_temp = 0.25

    # Transformed rewards (range in (0, 1], higher is better)
    pos_reward = torch.exp(-pos_err / pos_temp)
    ori_reward = torch.exp(-ori_err / ori_temp)

    # Weights to balance position vs orientation rewards
    w_pos = 0.6
    w_ori = 0.4

    total_reward = w_pos * pos_reward + w_ori * ori_reward

    components = {
        "pos_error": pos_err,
        "orient_error": ori_err,
        "pos_reward": pos_reward,
        "ori_reward": ori_reward
    }

    return total_reward, components
