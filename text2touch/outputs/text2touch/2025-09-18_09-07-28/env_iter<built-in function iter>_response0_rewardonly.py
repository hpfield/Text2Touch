@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    device = object_pos.device
    dim = object_pos.size(-1)

    # Position-based reward (requires 3D position)
    pos_reward = torch.tensor(0.0, device=device)
    if dim >= 3:
        obj_p = object_pos[0:3]
        goal_p = goal_pos[0:3]
        pos_err = torch.norm(obj_p - goal_p, p=2)
        pos_temp = 0.2  # temperature for position reward
        pos_reward = torch.exp(-pos_err / pos_temp)
    else:
        pos_reward = torch.tensor(0.0, device=device)

    # Orientation-based reward (requires quaternion [x,y,z,w] in 4 elements after position)
    ori_reward = torch.tensor(0.0, device=device)
    if dim >= 7:
        obj_q = object_pos[3:7]
        goal_q = goal_pos[3:7]
        dot = obj_q[0] * goal_q[0] + obj_q[1] * goal_q[1] + obj_q[2] * goal_q[2] + obj_q[3] * goal_q[3]
        dot = torch.clamp(dot, -1.0, 1.0)
        ori_diff = 2.0 * torch.acos(torch.abs(dot))
        ori_temp = 0.3  # temperature for orientation reward
        ori_reward = torch.exp(-ori_diff / ori_temp)
    else:
        ori_reward = torch.tensor(0.0, device=device)

    # Combine components into a total reward
    total_reward = 0.6 * pos_reward + 0.4 * ori_reward

    rewards = {
        "pos": pos_reward,
        "ori": ori_reward,
        "total": total_reward
    }

    return total_reward, rewards
