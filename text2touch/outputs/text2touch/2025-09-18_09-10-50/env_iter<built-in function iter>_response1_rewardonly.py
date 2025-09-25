@torch.jit.script
def compute_reward(
    obj_base_pos: torch.Tensor,
    goal_base_pos: torch.Tensor,
    obj_base_orn: torch.Tensor,
    goal_base_orn: torch.Tensor,
    obj_base_linvel: torch.Tensor,
    obj_base_angvel: torch.Tensor,
    n_tip_contacts: torch.Tensor,
    tip_contact_forces_mags: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Position error between object and goal (per-env)
    pos_diff = obj_base_pos - goal_base_pos
    pos_error = torch.norm(pos_diff, p=2, dim=-1)

    # Orientation error using quaternion dot product (per-env)
    quat_dot = torch.sum(obj_base_orn * goal_base_orn, dim=-1)
    ori_error = 1.0 - torch.abs(quat_dot)

    # Normalize rewards using exponential transform (per-env)
    pos_temp = 0.5
    transformed_pos = torch.exp(-pos_error / pos_temp)

    ori_temp = 0.5
    transformed_ori = torch.exp(-ori_error / ori_temp)

    # Encourage re-grasp / finger gaiting by allowing contact
    contact_presence = (n_tip_contacts > 0).to(torch.float)
    contact_reward = 0.2 * contact_presence

    # Detach-and-reposition signal: reward when contact forces are small (local detachment)
    force_mags_max, _ = tip_contact_forces_mags.max(dim=-1)
    detach_flag = (force_mags_max < 0.05).to(torch.float)
    detach_reward = 0.15 * detach_flag

    # Movement energy penalty to discourage excessive object motion
    lin_vel = torch.norm(obj_base_linvel, p=2, dim=-1)
    ang_vel = torch.norm(obj_base_angvel, p=2, dim=-1)
    energy = lin_vel * lin_vel + ang_vel * ang_vel
    energy_weight = 0.03

    # Per-env total reward (combining terms)
    per_env_reward = transformed_pos + transformed_ori + contact_reward + detach_reward - energy * energy_weight

    # Total reward (aggregate across environments)
    total_reward = per_env_reward.mean()

    rewards = {
        "pos_error": pos_error,
        "ori_error": ori_error,
        "transformed_pos": transformed_pos,
        "transformed_ori": transformed_ori,
        "contact_presence": contact_presence,
        "detach_reward": detach_reward,
        "energy": energy,
        "per_env_reward": per_env_reward
    }

    return total_reward, rewards
