"""Pinhole cameras for the fit. OpenCV convention: x right, y down, z forward, ``x_cam = R x_head + t``.

The head frame has +Y up and the face looking toward +Z. A camera at azimuth 0 sits in front of the face and
turns the head frame by ``diag(1, -1, -1)``. Positive azimuth puts the camera on the person's left (+X side):
``left45`` is +45 degrees, ``right45`` is -45.
"""

from __future__ import annotations

import math

import torch

DIAGONAL_35MM = 43.27  # mm, the diagonal of a 36 x 24 mm frame
DEFAULT_FOCAL_35MM = (
    26.0  # main camera of nearly every current phone (iPhone 26 mm, Pixel 25 mm, Galaxy 24 mm)
)


def focal_px(focal_35mm: float | None, width: int, height: int) -> float:
    """Focal length in pixels from the 35 mm equivalent, ``f = focal_35mm / 43.27 * image diagonal``."""
    return (focal_35mm or DEFAULT_FOCAL_35MM) / DIAGONAL_35MM * math.hypot(width, height)


def skew(w: torch.Tensor) -> torch.Tensor:
    """(..., 3) vectors to (..., 3, 3) cross-product matrices."""
    zero = torch.zeros_like(w[..., 0])
    return torch.stack(
        [zero, -w[..., 2], w[..., 1], w[..., 2], zero, -w[..., 0], -w[..., 1], w[..., 0], zero], dim=-1
    ).reshape(*w.shape[:-1], 3, 3)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues: axis-angle (..., 3) to rotation (..., 3, 3). Smooth at zero, so forward-mode AD works."""
    theta2 = (w * w).sum(-1)
    small = theta2 < 1e-8
    theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / theta**2)
    k = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def look_at(azimuth_deg: float, distance: float, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-to-camera rotation and translation of a camera on a circle around the head, facing the origin."""
    az = math.radians(azimuth_deg)
    center = torch.tensor([math.sin(az), 0.0, math.cos(az)], dtype=dtype) * distance
    z = -center / distance  # forward
    y = torch.tensor([0.0, -1.0, 0.0], dtype=dtype)  # image down
    x = torch.linalg.cross(y, z)  # right
    rot = torch.stack([x, y, z])
    return rot, -rot @ center


def project(points_cam: torch.Tensor, focal: torch.Tensor | float, center: torch.Tensor) -> torch.Tensor:
    """(..., 3) camera-space points to (..., 2) pixels. ``center`` is the principal point (..., 2) or (2,)."""
    return points_cam[..., :2] / points_cam[..., 2:3] * focal + center
