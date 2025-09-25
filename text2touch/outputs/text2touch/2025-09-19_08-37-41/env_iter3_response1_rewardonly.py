@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Ensure batch dimension
    if object_pos.dim() == 1:
        object_pos = object_pos.unsqueeze(0)
    if goal_pos.dim() == 1:
        goal_pos = goal_pos.unsqueeze(0)

    # Expect 7D pose: [pos(3), orn(4)]
    obj_pos = object_pos[:, 0:3]
    obj_orn = object_pos[:, 3:7]
    goal_p = goal_pos[:, 0:3]
    goal_orn = goal_pos[:, 3:7]

    # Position distance
    diff = obj_pos - goal_p
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)

    # Orientation similarity (quaternion dot product, with normalization)
    norm_obj = torch.sqrt((obj_orn * obj_orn).sum(dim=-1, keepdim=True) + 1e-8)
    norm_goal = torch.sqrt((goal_orn * goal_orn).sum(dim=-1, keepdim=True) + 1e-8)

    obj_orn_n = obj_orn / torch.clamp(norm_obj, min=1e-6)
    goal_orn_n = goal_orn / torch.clamp(norm_goal, min=1e-6)

    dot = (obj_orn_n * goal_orn_n).sum(dim=-1)
    dot_abs = dot.abs()
    dot_clamped = torch.clamp(dot_abs, 0.0, 1.0)

    orient_err = 1.0 - dot_clamped

    # Temperature parameters for transformed components
    pos_temp = 0.3
    orient_temp = 0.25

    # Component rewards
    pos_reward = torch.exp(-dist / pos_temp)
    orient_reward = torch.exp(-orient_err / orient_temp)

    # Weights for combined reward
    w_pos = 0.5
    w_orient = 0.5

    total_reward = w_pos * pos_reward + w_orient * orient_reward

    rewards = {
        "pos_reward": pos_reward,
        "orient_reward": orient_reward,
        "pos_dist": dist,
        "orient_error": orient_err,
        "total_reward": total_reward
    }

    return total_reward, rewards
