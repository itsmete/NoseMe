"""Which landmarks to trust: contour points, points facing away from the camera, outliers."""

from __future__ import annotations

import numpy as np
import torch

# MediaPipe's face outline (FACE_LANDMARKS_FACE_OVAL). These slide along the silhouette between views, so a
# fixed point on the FLAME surface only approximates them.
FACE_OVAL = (
    10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176,
    234, 251, 284, 288, 297, 323, 332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454,
)  # fmt: skip


def static_weights(landmark_indices: np.ndarray, oval_weight: float) -> np.ndarray:
    """One weight per embedded landmark: 1, or ``oval_weight`` for the face outline."""
    return np.where(np.isin(landmark_indices, FACE_OVAL), oval_weight, 1.0)


def visibility(points_cam: torch.Tensor, normals_cam: torch.Tensor, lo: float = 0.1, hi: float = 0.5):
    """0 to 1 per landmark: how squarely the surface faces the camera (smoothstep of the normal-ray cosine).

    ``lo`` is about 84 degrees off the view ray (edge on) and ``hi`` is 60 degrees. A cheek landmark on the
    far side of a profile photo gets 0, so MediaPipe guesses for hidden points do not pull the fit.
    """
    ray = -torch.nn.functional.normalize(points_cam, dim=-1)  # surface point to camera
    t = ((normals_cam * ray).sum(-1) - lo) / (hi - lo)
    t = t.clamp(0.0, 1.0)
    return t * t * (3 - 2 * t)


def geman_mcclure_weight(residual_norm: torch.Tensor, c: float) -> torch.Tensor:
    """IRLS weight of the Geman-McClure loss: 1 for small residuals, falling toward 0 past ``c`` sigma."""
    return 1.0 / (1.0 + (residual_norm / c) ** 2) ** 2
