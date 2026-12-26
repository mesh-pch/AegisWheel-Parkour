"""Differentiable SO(3) rotation utilities (MuJoCo wxyz quaternion convention)."""

from __future__ import annotations

import math
import torch


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert MuJoCo wxyz quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    """First two columns of rotation matrix ``(..., 3, 3)`` -> ``(..., 6)``."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def base_yaw(R: torch.Tensor) -> torch.Tensor:
    """Extract yaw angle from rotation matrix ``(..., 3, 3)``."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    """Heading rotation matrix ``R_z(yaw)`` from ``(..., 3, 3)`` (smooth, no atan2 singularity)."""
    x, y = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(x * x + y * y + 1e-12)
    c, s = x / n, y / n
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).unflatten(-1, (3, 3))


def skew(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric cross-product matrix ``[v]_x`` for ``(..., 3)``."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), dim=-1).unflatten(-1, (3, 3))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Exponential map ``so(3) -> SO(3)`` (Rodrigues formula, smooth at 0)."""
    th2 = (w * w).sum(-1, keepdim=True)
    th = torch.sqrt(th2 + 1e-12)
    small = th2 < 1e-6
    A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th).unsqueeze(-1)
    B = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2.clamp(min=1e-12)).unsqueeze(-1)
    K = skew(w)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return I + A * K + B * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithmic map ``SO(3) -> so(3)`` (rotation vector, smooth near identity)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    th = torch.acos(cos_th)
    sin_th = torch.sin(th)
    scale = torch.where(th < 1e-3, 0.5 + th * th / 12.0, th / (2.0 * sin_th.clamp(min=1e-7)))
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        dim=-1,
    )
    return scale.unsqueeze(-1) * v


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
