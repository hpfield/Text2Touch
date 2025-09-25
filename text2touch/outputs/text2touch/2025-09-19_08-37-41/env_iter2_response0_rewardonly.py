@torch.jit.script
def compute_reward(active_pos: torch.Tensor,
                   active_quat: torch.Tensor,
                   tip_contacts: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting an object via re-grasping / finger gaiting.
    - active_pos: (num_envs, 3) vector from object to goal in the manipulation frame.
    - active_quat: (num_envs, 4) quaternion representing orientation error between object and goal
                   (w, x, y, z). Assumed to be a valid unit quaternion.
    - tip_contacts: (num_envs, n_tips) or (num_envs,) indicating current tip-object contact state/count.
    Returns:
      - total_reward: (num_envs,) per-env reward
      - info: dict[str, Tensor] with individual reward components
    """
    device = active_pos.device

    # Pose error magnitude
    pos_err = torch.norm(active_pos, p=2, dim=-1)

    # Orientation error from relative quaternion difference
    w = active_quat[:, 0]
    w = torch.clamp(torch.abs(w), 0.0, 1.0)
    orient_err = 2.0 * torch.acos(w)

    # Flatten tip_contacts to per-env scalar
    n_tip_contacts = tip_contacts
    if tip_contacts.dim() > 1:
        n_tip_contacts = tip_contacts.sum(dim=-1)
    n_tip_contacts = n_tip_contacts.to(active_pos.dtype)

    # Detachment reward: higher when there are fewer contacts (encourage detachment during reposition)
    detach_reward = torch.exp(-0.4 * n_tip_contacts)

    # Sparse success reward: bonus when both pose and orientation are very close
    close_to_goal = (pos_err < 0.02) & (orient_err < 0.05)
    sparse_reward = close_to_goal.to(active_pos.dtype)

    # Positional/orientation reward shaping
    pos_temp = 0.10
    orient_temp = 0.25
    pos_reward = torch.exp(-pos_err / pos_temp)
    orient_reward = torch.exp(-orient_err / orient_temp)

    # Combine with modest weights to form the total per-env reward
    total_reward = pos_reward + orient_reward + detach_reward * 0.6 + sparse_reward * 0.8

    info = {
        "pos_error": pos_err,
        "orient_error": orient_err,
        "detach_reward": detach_reward,
        "sparse_reward": sparse_reward,
        "total_reward": total_reward
    }

    return total_reward, info
