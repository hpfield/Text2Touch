@torch.jit.script
def compute_reward(
    obj_base_pos: torch.Tensor,
    goal_base_pos: torch.Tensor,
    obj_base_orn: torch.Tensor,
    goal_base_orn: torch.Tensor,
    n_tip_contacts: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Internal hyperparameters (not inputs)
    pos_temp = 0.5
    ori_temp = 0.5
    detach_temp = 1.0

    # Position distance to goal (in world frame)
    pos_diff = obj_base_pos - goal_base_pos
    dist_to_goal = torch.norm(pos_diff, p=2, dim=-1)

    # Orientation difference (quaternion-based)
    dot = (obj_base_orn * goal_base_orn).sum(dim=-1)
    dot = torch.clamp(dot, -1.0, 1.0)
    ori_angle = 2.0 * torch.acos(torch.clamp(torch.abs(dot), -1.0, 1.0))

    # Detach/re-grasp reward: encourage reducing contact count
    n_tip_contacts_f32 = n_tip_contacts.to(torch.float32)
    detach_reward = torch.exp(-n_tip_contacts_f32 / detach_temp)

    # Transform distance/orientation into [0, 1] like rewards
    pos_reward = torch.exp(-dist_to_goal / pos_temp)
    ori_reward = torch.exp(-ori_angle / ori_temp)

    # Combine with weights that sum to 1
    total_reward = 0.4 * pos_reward + 0.4 * ori_reward + 0.2 * detach_reward

    components = {
        "pos_reward": pos_reward,
        "ori_reward": ori_reward,
        "detach_reward": detach_reward,
        "total_reward": total_reward
    }

    return total_reward, components
