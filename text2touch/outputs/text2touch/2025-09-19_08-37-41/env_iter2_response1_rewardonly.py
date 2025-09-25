@torch.jit.script
def compute_reward(
    obj_base_pos: torch.Tensor,
    goal_base_pos: torch.Tensor,
    obj_base_orn: torch.Tensor,
    goal_base_orn: torch.Tensor,
    n_good_contacts: torch.Tensor,
    n_tip_contacts: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    device = obj_base_pos.device

    # Positional error between object and goal
    pos_error = torch.norm(obj_base_pos - goal_base_pos, p=2, dim=-1)

    # Orientation error between object and goal (using unit quaternions)
    dot = torch.sum(obj_base_orn * goal_base_orn, dim=-1)
    dot = torch.clamp(dot, -1.0, 1.0)
    ori_error = 1.0 - torch.abs(dot)

    # Transformations (Gaussian-like shaping) with learned-like temperatures
    pos_temp = torch.tensor(0.25, device=device)
    ori_temp = torch.tensor(0.25, device=device)

    pos_comp = torch.exp(- (pos_error / pos_temp) * (pos_error / pos_temp))
    ori_comp = torch.exp(- (ori_error / ori_temp) * (ori_error / ori_temp))

    # Detachment component to encourage local detachment/regrasping during manipulation
    eps = torch.tensor(1e-6, device=device)
    detach_ratio = n_good_contacts / (n_tip_contacts + eps)
    detach_comp = 1.0 - detach_ratio
    detach_comp = torch.clamp(detach_comp, 0.0, 1.0)

    # Weights for each component
    w_pos = torch.tensor(1.0, device=device)
    w_ori = torch.tensor(0.8, device=device)
    w_det = torch.tensor(0.5, device=device)

    # Total reward per environment
    reward = w_pos * pos_comp + w_ori * ori_comp + w_det * detach_comp

    components = {
        "pos_component": pos_comp,
        "ori_component": ori_comp,
        "detach_component": detach_comp,
        "total": reward
    }

    return reward, components
