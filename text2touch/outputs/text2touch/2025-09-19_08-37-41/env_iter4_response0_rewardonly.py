@torch.jit.script
def compute_reward(active_pos: torch.Tensor, active_quat: torch.Tensor, n_tip_contacts: torch.Tensor, n_good_contacts: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting an object to a target pose with possible detachment/re-grasping.

    Inputs (all tensors on the correct device):
    - active_pos: (num_envs, 3) difference between object pose and goal in the centered/world frame
    - active_quat: (num_envs, 4) relative orientation quaternion between object and goal (obj_base_orn * conjugate(goal_base_orn))
    - n_tip_contacts: (num_envs,) number of finger tips currently contacting the object
    - n_good_contacts: (num_envs,) number of fingertip contacts in a pose-appropriate region

    Returns:
    - total_reward: (num_envs,) scalar reward per environment
    - reward_components: dict with individual weighted components
    """

    # Transformation temperatures (not inputs)
    pos_tau = 0.6
    ori_tau = 0.7
    detach_tau = 0.5
    regrasp_tau = 0.6

    # Weights for each component (tuned heuristically)
    weight_pos = 0.50
    weight_ori = 0.40
    weight_detach = 0.08
    weight_regrasp = 0.02

    # Position error and positive shaping reward
    pos_error = torch.norm(active_pos, p=2, dim=-1)
    pos_reward = torch.exp(-pos_error * pos_tau)
    component_pos = weight_pos * pos_reward

    # Orientation error (angle derived from quaternion)
    w = active_quat[:, 0]
    abs_w = torch.abs(w)
    angle_error = 2.0 * torch.acos(torch.clamp(abs_w, -1.0, 1.0))
    ori_reward = torch.exp(-angle_error * ori_tau)
    component_ori = weight_ori * ori_reward

    # Detach reward: encourage detaching contacts to reposition
    detach_reward = torch.exp(-n_tip_contacts * detach_tau)
    component_detach = weight_detach * detach_reward

    # Regrasp bonus: reward when there are good contacts and object is near goal
    has_good_contacts = (n_good_contacts > 0).to(active_pos.dtype)
    regrasp_bonus = has_good_contacts * 0.25 * torch.exp(-pos_error * regrasp_tau)
    component_regrasp = weight_regrasp * regrasp_bonus

    # Total reward is the sum of components
    total_reward = component_pos + component_ori + component_detach + component_re
