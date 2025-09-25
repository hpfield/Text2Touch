@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting objects via re-grasping / finger gaiting.
    - object_pos and goal_pos are per-environment pose vectors.
    - If the last dimension encodes [x, y, z, qx, qy, qz, qw] (D >= 7), orientation is considered.
    - If only [x, y, z] is provided (D >= 3 but D < 7), only translation reward is computed.
    """
    D = object_pos.shape[1]
    N = object_pos.shape[0]

    # Temperature parameters (not inputs)
    pos_temp = 0.08
    ori_temp = 0.25

    # Weights for translation and orientation components
    w_pos = 1.0
    w_ori = 0.8

    # Translation-based component
    if D >= 3:
        pos_err = torch.norm(object_pos[:, 0:3] - goal_pos[:, 0:3], dim=1)
        pos_comp = torch.exp(-pos_err / pos_temp)
    else:
        pos_comp = torch.zeros(N, device=object_pos.device, dtype=object_pos.dtype)

    # Orientation-based component (if quaternions are provided)
    if D >= 7:
        q1 = object_pos[:, 3:7]
        q2 = goal_pos[:, 3:7]
        dot = (q1 * q2).sum(dim=1)
        dot = torch.abs(dot)
        dot = torch.clamp(dot, -1.0, 1.0)
        ang = 2.0 * torch.acos(dot)  # orientation difference angle in radians
        ori_comp = torch.exp(-ang / ori_temp)
    else:
        ori_comp = torch.zeros(N, device=object_pos.device, dtype=object_pos.dtype)

    reward = w_pos * pos_comp + w_ori * ori_comp

    components = {
        "pos_reward": pos_comp,
        "ori_reward": ori_comp,
        "total_reward": reward
    }

    return reward, components
