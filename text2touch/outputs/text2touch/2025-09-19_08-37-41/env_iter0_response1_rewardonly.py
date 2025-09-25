@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting an object via finger gaiting/re-grasping.
    Assumes the last dimension of object_pos/goal_pos encodes:
        [object_position_xyz (3), object_orientation_quat (4)]
    Returns:
        total_reward: per-environment scalar reward
        components: dictionary with individual reward components
    """

    # Dimensions for pose representation
    pos_dim = 3
    orn_dim = 4

    # Extract position and orientation from inputs
    obj_xyz = object_pos[..., 0:pos_dim]
    goal_xyz = goal_pos[..., 0:pos_dim]

    obj_orn = object_pos[..., pos_dim:pos_dim+orn_dim]
    goal_orn = goal_pos[..., pos_dim:pos_dim+orn_dim]

    # Position error (L2 distance)
    pos_error = torch.norm(obj_xyz - goal_xyz, p=2, dim=-1)

    # Orientation error (quat distance)
    dot = torch.sum(obj_orn * goal_orn, dim=-1)
    dot = torch.clamp(dot, -1.0, 1.0)
    ori_angle = 2.0 * torch.acos(torch.abs(dot))

    # Internal temperature parameters (not provided as inputs)
    pos_sigma = 0.05
    ori_sigma = 0.25

    # Transformed components (Gaussian-like shaping)
    pos_reward = torch.exp(-pos_error * pos_error / (2.0 * pos_sigma * pos_sigma))
    ori_reward = torch.exp(-ori_angle * ori_angle / (2.0 * ori_sigma * ori_sigma))

    # Weighted total reward
    total_reward = 0.6 * pos_reward + 0.4 * ori_reward

    components = {
        "position": pos_reward,
        "orientation": ori_reward,
        "total": total_reward
    }

    return total_reward, components
