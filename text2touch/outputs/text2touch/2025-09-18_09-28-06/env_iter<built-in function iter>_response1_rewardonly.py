@torch.jit.script
def compute_reward(active_pos: torch.Tensor, active_quat: torch.Tensor, n_good_contacts: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for object repositioning and reorientation via re-grasping / finger gaiting.

    Inputs (must correspond to environment attributes):
      - active_pos: relative position of the object w.r.t. the goal, shape (N, 3)
      - active_quat: relative orientation as a quaternion between object and goal, shape (N, 4)
      - n_good_contacts: number of "good" contacts supporting manipulation, shape (N,)

    Outputs:
      - reward: per-environment scalar reward, shape (N,)
      - components: dict of individual reward components (tensors), for debugging/diagnostics
    """
    device = active_pos.device
    pos_temp = 0.15   # temperature for position shaping (internal, not a model input)
    ori_temp = 0.25   # temperature for orientation shaping (internal, not a model input)

    # Position error magnitude (distance to target)
    pos_error = torch.norm(active_pos, p=2, dim=-1)

    # Orientation error from relative quaternion: angle difference from identity
    # active_quat is [w, x, y, z] for the relative rotation; w is at index 0
    cos_angle = torch.clamp(active_quat[:, 0], -1.0, 1.0)
    ori_angle = 2.0 * torch.acos(cos_angle)

    # Transform errors into shaped rewards with internal temperatures
    pos_term = torch.exp(-0.5 * (pos_error / pos_temp) ** 2)
    ori_term = torch.exp(-0.5 * (ori_angle / ori_temp) ** 2)

    # Encourage re-grasping / finger gaiting with good contact diversity
    # If there are any good contacts, give a small positive boost; otherwise a small penalty
    detach_pos_term = torch.tensor(0.15, dtype=pos_error.dtype, device=device)
    detach_neg_term = torch.tensor(-0.05, dtype=pos_error.dtype, device=device)
    detach_term = torch.where(n_good_contacts > 0, detach_pos_term, detach_neg_term)

    # Total per-env reward (vectorized over environments)
    reward = pos_term + ori_term + detach_term

    components = {
        "pos_error": pos_error,
        "pos_term": pos_term,
        "ori_angle": ori_angle,
        "ori_term": ori_term,
        "detach_term": detach_term,
    }

    return reward, components
