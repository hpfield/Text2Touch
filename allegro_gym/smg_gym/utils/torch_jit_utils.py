# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
import numpy as np

from isaacgym.torch_utils import quat_mul
from isaacgym.torch_utils import quat_from_angle_axis
from isaacgym.torch_utils import torch_rand_float


@torch.jit.script
def scale_transform(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """
    Normalizes a given input tensor to a range of [-1, 1].

    @note It uses pytorch broadcasting functionality to deal with batched input.

    Args:
        x: Input tensor of shape (N, dims).
        lower: The minimum value of the tensor. Shape (dims,)
        upper: The maximum value of the tensor. Shape (dims,)

    Returns:
        Normalized transform of the tensor. Shape (N, dims)
    """
    # default value of center
    offset = (lower + upper) * 0.5
    # return normalized tensor
    return 2 * (x - offset) / (upper - lower)


@torch.jit.script
def unscale_transform(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """
    Denormalizes a given input tensor from range of [-1, 1] to (lower, upper).

    @note It uses pytorch broadcasting functionality to deal with batched input.

    Args:
        x: Input tensor of shape (N, dims).
        lower: The minimum value of the tensor. Shape (dims,)
        upper: The maximum value of the tensor. Shape (dims,)

    Returns:
        Denormalized transform of the tensor. Shape (N, dims)
    """
    # default value of center
    offset = (lower + upper) * 0.5
    # return normalized tensor
    return x * (upper - lower) * 0.5 + offset

@torch.jit.script
def scale_new_range(x: torch.Tensor, min1: torch.Tensor, max1: torch.Tensor, min2: torch.Tensor, max2: torch.Tensor) -> torch.Tensor: 
    """
    Re-scale x from range (min1, max1) to (min2, max2).

    @note It uses pytorch broadcasting functionality to deal with batched input.

    Args:
        x: Input tensor of shape (N, dims).
        min1: The minimum value of the tensor. Shape (dims,)
        max1: The maximum value of the tensor. Shape (dims,)
        min2: The minimum value of the tensor. Shape (dims,)
        max2: The maximum value of the tensor. Shape (dims,)

    Returns:
        Clamped transform of the tensor. Shape (N, dims)
    """
    return ((x - min1) / (max1 - min1)) * (max2 - min2) + min2


@torch.jit.script
def saturate(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """
    Clamps a given input tensor to (lower, upper).

    @note It uses pytorch broadcasting functionality to deal with batched input.

    Args:
        x: Input tensor of shape (N, dims).
        lower: The minimum value of the tensor. Shape (dims,)
        upper: The maximum value of the tensor. Shape (dims,)

    Returns:
        Clamped transform of the tensor. Shape (N, dims)
    """
    return torch.max(torch.min(x, upper), lower)


@torch.jit.script
def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
    return quat_mul(quat_from_angle_axis(rand0 * np.pi, x_unit_tensor),
                    quat_from_angle_axis(rand1 * np.pi, y_unit_tensor))

@torch.jit.script
def rand_between_range(min_range, max_range, shape, device):
    # type: (Tensor, Tensor, Tuple[int, int], str) -> Tensor
    '''
    Create a random vector of size (n, min_vector.shape) between the ranges
    min_range and max_range
    '''
    return min_range + torch.rand(*shape, device=device) * (max_range - min_range)

@torch.jit.script
def lgsk_kernel(x: torch.Tensor, scale: float = 50.0, eps: float = 2) -> torch.Tensor:
    """Defines logistic kernel function to bound input

    Ref: https://arxiv.org/abs/1901.08652 (page 15)

    Args:
        x: Input tensor.
        scale: Scaling of the kernel function (controls how wide the 'bell' shape is')
        eps: Controls how 'tall' the 'bell' shape is.

    Returns:
        Output tensor computed using kernel.
    """
    scaled = x * scale
    return 1.0 / (scaled.exp() + eps + (-scaled).exp())

@torch.jit.script
def torch_rand_noise(var, shape, device):
    # type: (float, Tuple[int, int], str) -> Tensor
    return var * torch.randn(*shape, device=device) 

@torch.jit.script
def torch_random_dir(num_envs_to_reset: int, device: str) -> torch.Tensor:
    phi = torch_rand_float(0.0, 2*np.pi, (num_envs_to_reset, 1), device).squeeze(-1)
    costheta = torch_rand_float(-1.0, 1.0, (num_envs_to_reset, 1), device).squeeze(-1)
    theta = torch.arccos(costheta)

    return torch.stack([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta)
    ], dim=-1)


@torch.jit.script
def torch_random_dir_in_range(num_envs_to_reset: int, range_moderator: float, device: str) -> torch.Tensor:
    '''
    Create a direction vector within limits of the z axis
    range_moderator: value ranging from 0 to 1 for angle 0 to pi from z axis
    '''
    phi = torch_rand_float(0.0, 2*np.pi, (num_envs_to_reset, 1), device).squeeze(-1)
    costheta = torch_rand_float(-(2.0 * range_moderator - 1.0), 1.0, (num_envs_to_reset, 1), device).squeeze(-1)
    theta = torch.arccos(costheta)

    return torch.stack([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta)
    ], dim=-1)

# @torch.jit.script
# def torch_random_dir_in_range(num_envs_to_reset: int, range_moderator: float, device: str) -> torch.Tensor:

#     random_sign = torch.sign(torch.randn(num_envs_to_reset, device=device))
#     phi = torch_rand_float(0.0, 2*np.pi, (num_envs_to_reset, 1), device).squeeze(-1)
#     costheta = torch_rand_float(-(range_moderator - 1.0), 1.0, (num_envs_to_reset, 1), device).squeeze(-1) * random_sign
#     theta = torch.arccos(costheta)

#     return torch.stack([
#         torch.sin(theta) * torch.cos(phi),
#         torch.sin(theta) * torch.sin(phi),
#         torch.cos(theta)
#     ], dim=-1)


@torch.jit.script
def torch_random_cardinal_dir(num_envs_to_reset: int, device: str) -> torch.Tensor:

    cardinal_dirs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ], device=device)

    choice = torch.randint(low=0, high=6, size=(num_envs_to_reset, 1), device=device, dtype=torch.long)

    return cardinal_dirs[choice].squeeze()


@torch.jit.script
def quat_to_mat(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Covert a batch of quaternion into a full three-dimensional rotation matrix.
 
    Input
    :param Q: A batch of 4 element array representing the quaternion (q0,q1,q2,q3) 
 
    Output
    :return: A nx9 element matrix representing the full 3D rotation matrix. 
             This rotation matrix converts a point in the local reference 
             frame to a point in the global reference frame.
    """
    d = quaternion[:, 0] * quaternion[:, 0] + quaternion[:, 1] * quaternion[:, 1] + quaternion[:, 2] * quaternion[:, 2] + quaternion[:, 3] * quaternion[:, 3]
    s = 2.0 / d
    xs = quaternion[:, 0] * s
    ys = quaternion[:, 1] * s
    zs = quaternion[:, 2] * s
    wx = quaternion[:, 3] * xs
    wy = quaternion[:, 3] * ys
    wz = quaternion[:, 3] * zs
    xx = quaternion[:, 0] * xs
    xy = quaternion[:, 0] * ys
    xz = quaternion[:, 0] * zs
    yy = quaternion[:, 1] * ys
    yz = quaternion[:, 1] * zs
    zz = quaternion[:, 2] * zs
    
    return torch.stack([1.0 - (yy + zz), xy - wz, xz + wy,
                        xy + wz, 1.0 - (xx + zz), yz - wx,
                        xz - wy, yz + wx, 1.0 - (xx + yy)], 1)
