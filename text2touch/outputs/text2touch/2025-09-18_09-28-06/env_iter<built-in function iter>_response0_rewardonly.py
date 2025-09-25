@torch.jit.script
def compute_reward(object_pos: torch.Tensor, goal_pos: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Reward function for repositioning and reorienting an object to a target pose
    via re-grasping / finger gaiting. This version focuses on position alignment
    and provides a differentiable, bounded reward to guide learning.

    Inputs:
        object_pos: Tensor of shape (..., D) representing the object's current position (and possibly orientation).
        goal_pos:   Tensor of shape (..., D) representing the target position (and possibly orientation).

    Outputs:
        reward: Tensor of shape (...,) containing the per-env total reward.
        components: Dict[str, Tensor] with individual reward components for analysis.
    """
    # Difference in position (assumes last dimension encodes spatial coordinates)
    delta = object_pos - goal_pos
    dist = torch.norm(delta, p=2, dim=-1)

    # Temperature for the exponential shaping (not an input)
    pos_temp = 0.15  # meters
    pos_reward = torch.exp(-dist / pos_temp)

    # Optional: binary indicator if the object is sufficiently close to the target
    goal_threshold = 0.03  # meters
    goal_reached = (dist < goal_threshold).to(dtype=torch.float32)

    reward = pos_reward

    components = {
        "dist": dist,
        "pos_reward": pos_reward,
        "goal_reached": goal_reached
    }

    return reward, components
