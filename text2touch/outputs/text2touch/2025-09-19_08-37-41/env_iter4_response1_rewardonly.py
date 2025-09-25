@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Temperature hyperparameters for shaping (not inputs)
    pos_temp: float = 0.25
    orient_temp: float = 0.25
    eps: float = 1e-6

    # Position error between object and goal (take first 3 dims as XYZ)
    obj_pos_xyz = object_pos[..., 0:3]
    goal_pos_xyz = goal_pos[..., 0:3]
    pos_diff = obj_pos_xyz - goal_pos_xyz
    pos_err = torch.norm(pos_diff, p=2, dim=-1)

    # Determine if orientation is provided (requires at least 7 dims: pos(3) + quat(4))
    has_ori: bool = (object_pos.size(-1) >= 7) and (goal_pos.size(-1) >= 7)

    # Orientation error and its shaped reward (initialized to zero if not available)
    orient_err = torch.zeros_like(pos_err)
    orient_comp = torch.zeros_like(pos_err)

    if has_ori:
        obj_ori = object_pos[..., 3:7]
        goal_ori = goal_pos[..., 3:7]

        # Normalize quaternions safely
        norm_obj = torch.sqrt((obj_ori * obj_ori).sum(dim=-1, keepdim=True) + eps)
        norm_goal = torch.sqrt((goal_ori * goal_ori).sum(dim=-1, keepdim=True) + eps)
        obj_norm = obj_ori / norm_obj
        goal_norm = goal_ori / norm_goal

        dot = (obj_norm * goal_norm).sum(dim=-1)
        dot_clamped = torch.clamp(dot, -1.0, 1.0)
        orient_err = 1.0 - torch.abs(dot_clamped)
        orient_comp = torch.exp(-orient_err / orient_temp)

    # Positional shaping reward (maximize closer to goal)
    pos_comp = torch.exp(-pos_err / pos_temp)

    # Bonus for near-goal state
    if has_ori:
        near = (pos_err < 0.05) & (orient_err < 0.02)
    else:
        near = pos_err < 0.05
    bonus = torch.where(near, torch.ones_like(pos_err), torch.zeros_like(pos_err))

    # Total reward (weighted sum of components)
    total = 0.6 * pos_comp + 0.3 * orient_comp + 0.1 * bonus

    rewards: Dict[str, torch.Tensor] = {
        "pos_err": pos_err,
        "pos_comp": pos_comp,
        "orient_err": orient_err,
        "orient_comp": orient_comp,
        "bonus": bonus
    }

    return total, rewards
