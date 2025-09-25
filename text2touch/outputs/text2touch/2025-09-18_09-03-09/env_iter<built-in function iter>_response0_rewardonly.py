@torch.jit.script
def compute_reward(
    obj_base_pos: torch.Tensor,
    obj_base_orn: torch.Tensor,
    goal_base_pos: torch.Tensor,
    goal_base_orn: torch.Tensor,
    active_pos: torch.Tensor,
    active_quat: torch.Tensor,
    n_good_contacts: torch.Tensor,
    n_tip_contacts: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Temperature hyperparameters (not inputs)
    pose_temp: float = 0.05
    orient_temp: float = 0.50
    detach_temp: float = 0.50

    # Reward weights for each component
    w_pose: float = 0.5
    w_orient: float = 0.3
    w_detach: float = 0.2

    # Pose-based reward: closer object to the target pose yields higher reward
    pos_err = torch.norm(active_pos, p=2, dim=-1)
    pose_reward = torch.exp(-pos_err / pose_temp)

    # Orientation-based reward: use the difference quaternion (active_quat) to estimate angular error
    # active_quat is assumed to be (N, 4) and stores the relative rotation needed to align with the target
    q_scalar = active_quat[:, 3]
    cos_half = torch.abs(q_scalar)
    cos_half = torch.clamp(cos_half, -1.0, 1.0)
    orient_err = 2.0 * torch.asin(torch.clamp( torch.sqrt(1.0 - cos_half * cos_half), -1.0, 1.0))
    # Fallback: if asin-based formulation is unstable, fallback to acos-based
    orient_err = torch.where(torch.isfinite(orient_err), orient_err, 2.0 * torch.acos(cos_half))
    orient_reward = torch.exp(-orient_err / orient_temp)

    # Detach/re-grasp encouragement: reward higher when fewer good contacts are present
    detach_reward = torch.exp(-n_good_contacts.float() / detach_temp)

    # Total reward (per-env)
    total_reward = w_pose * pose_reward + w_orient * orient_reward + w_detach * detach_reward

    rewards = {
        "pose_reward": pose_reward,
        "orientation_reward": orient_reward,
        "detach_reward": detach_reward,
        "pos_error": pos_err,
        "orient_error": orient_err,
        "n_good_contacts": n_good_contacts,
        "n_tip_contacts": n_tip_contacts
    }

    return total_reward, rewards
