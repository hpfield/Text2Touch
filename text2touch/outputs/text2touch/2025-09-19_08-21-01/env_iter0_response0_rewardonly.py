@torch.jit.script
def compute_reward(object_pos: torch.Tensor,
                   object_orn: torch.Tensor,
                   goal_pos: torch.Tensor,
                   goal_orn: torch.Tensor,
                   n_tip_contacts: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting an object via re-grasping / finger gaiting.
    - Encourages bringing the object to a target position and orientation.
    - Encourages detaching and locally re-positioning contacts (penalizes tip contacts).
    - Provides a bonus when near the goal pose with no active fingertip contacts.

    Assumptions:
    - Inputs are batched with shape (N, 3) for positions and (N, 4) for quaternions.
    - n_tip_contacts is of shape (N,) indicating number of active fingertip contacts with the object.

    Returns:
    - total_reward: Tensor of shape (N,) with per-env rewards.
    - rewards: Dict[str, Tensor] containing individual reward components for inspection.
    """

    # Position error (L2 distance to goal)
    pos_err = torch.norm(object_pos - goal_pos, dim=-1)

    # Orientation error (quaternion distance). q1 and q2 are assumed to be unit quaternions.
    dot = (object_orn * goal_orn).sum(dim=-1)
    dot = dot.clamp(-1.0, 1.0)
    or_err = 2.0 * torch.acos(torch.abs(dot))

    # Reward components
    pos_reward = -pos_err                # closer to goal -> higher reward
    orn_reward = -or_err                  # smaller angular error -> higher reward

    # Detach/regrasp penalty: more tip contacts -> more penalty (we want detachment)
    contact_penalty = -0.25 * n_tip_contacts

    # Bonus for reaching near-goal pose with no active fingertip contacts
    pos_thr = 0.05   # 5 cm tolerance
    orn_thr = 0.2    # ~11 degrees
    goal_reached = (pos_err < pos_thr) & (or_err < orn_thr) & (n_tip_contacts == 0)
    bonus = torch.where(goal_reached, torch.ones_like(pos_err), torch.zeros_like(pos_err))

    # Total reward (weighted sum of components)
    total_reward = pos_reward + 0.5 * orn_reward + contact_penalty + bonus

    rewards = {
        "pos_reward": pos_reward,
        "orn_reward": orn_reward,
        "contact_penalty": contact_penalty,
        "bonus": bonus
    }

    return total_reward, rewards
