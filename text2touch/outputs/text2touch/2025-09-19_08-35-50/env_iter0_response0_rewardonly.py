@torch.jit.script
def compute_reward(
    object_pos: torch.Tensor,
    goal_pos: torch.Tensor,
    object_orn: torch.Tensor,
    goal_orn: torch.Tensor,
    tip_contacts: torch.Tensor,
    n_tip_contacts: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    # Ensure batch-dimension for single-step inputs
    if object_pos.dim() == 1:
        object_pos = object_pos.unsqueeze(0)
        goal_pos = goal_pos.unsqueeze(0)
        object_orn = object_orn.unsqueeze(0)
        goal_orn = goal_orn.unsqueeze(0)
        tip_contacts = tip_contacts.unsqueeze(0)
        n_tip_contacts = n_tip_contacts.unsqueeze(0)

    device = object_pos.device
    dtype = object_pos.dtype

    # Positional error and reward
    pos_diff = object_pos - goal_pos
    pos_dist = torch.norm(pos_diff, p=2, dim=-1)  # shape: (N,)
    pos_temp = 2.0  # temperature for positional reward
    pos_reward = torch.exp(-pos_temp * pos_dist)  # in (0, 1]

    # Orientation error and reward
    # Orientation difference via quaternion dot product: diff_angle ~ 2*acos(|dot|) for unit quats
    dot = torch.sum(object_orn * goal_orn, dim=-1)
    dot = torch.clamp(dot, -1.0, 1.0)
    abs_dot = torch.abs(dot)
    abs_dot = torch.clamp(abs_dot, -1.0, 1.0)
    ori_dist = 2.0 * torch.acos(abs_dot)  # in [0, pi]
    ori_temp = 0.8  # temperature for orientation reward
    ori_reward = torch.exp(-ori_temp * ori_dist)

    # Detach/re-grasp reward based on finger contacts
    # n_tip_contacts: number of tips in contact with the object per env (shape: (N,))
    # tip_contacts shape is assumed (N, T) for T tips; we infer T from last dim
    T = tip_contacts.size(-1)
    n_tip_contacts_vec = n_tip_contacts
    if n_tip_contacts.dim() > 1:
        n_tip_contacts_vec = n_tip_contacts.squeeze(-1)

    # Cast to the same dtype as pos_dist for safe arithmetic
    n_tip_contacts_float = n_tip_contacts_vec.to(pos_dist.dtype)
    detach_fraction = 1.0 - (n_tip_contacts_float / float(T))  # higher when fewer tips touching
    detach_fraction = torch.clamp(detach_fraction, 0.0, 1.0)
    detach_reward = detach_fraction  # in [0, 1]

    # Bonus when both pose and orientation are close to the goal
    pos_thr = 0.04  # meters
    ori_thr = 0.5235987755982989  # 30 degrees in radians
    goal_reached = (pos_dist < pos_thr) & (ori_dist < ori_thr)
    bonus_scalar = torch.tensor(0.25, dtype=dtype, device=device)
    bonus = torch.where(goal_reached, bonus_scalar, torch.zeros_like(pos_dist))

    # Weighted sum to produce total reward
    w_pos = 0.5
    w_ori = 0.25
    w_detach = 0.25
    total_reward = w_pos * pos_reward + w_ori * ori_reward + w_detach * detach_reward + bonus

    components: Dict[str, torch.Tensor] = {
        "pos_reward": pos_reward,
        "ori_reward": ori_reward,
        "detach_reward": detach_reward,
        "bonus": bonus
    }

    return total_reward, components
