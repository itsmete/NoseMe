"""Where MediaPipe reads each landmark, next to the point the dense embedding gives it on the FLAME surface.

MediaPipe does not put its landmarks on the surface points of the embedding: on rendered heads it is off by
about 4 mm (RMS, seen in the image), and most of that is the same for every head and view. ``measure_bias``
finds that fixed part, one 3D offset per landmark in the FLAME frame, from rendered heads whose true shape
and cameras are known. ``LandmarkFlame(offset=...)`` adds it, so the fit compares like with like.

What is left differs from head to head and moves the fitted shape. ``learn_shape_map`` learns, on the same
renders, the linear map from a fitted shape to the likeliest true one; ``fit_views`` ends on it.

The offsets come from FLAME renders, so the file lives in ``assets/learned/`` (gitignored), never in the
repo. ``scripts/build_landmark_bias.py`` makes it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.fit.camera import focal_px, project
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.synthetic import Scene
from noseme_ml.fit.weights import visibility

FILE = "learned/landmark_bias.npz"
MAKE = "python scripts/build_landmark_bias.py"


def load_bias(landmark_ids: np.ndarray, assets: Path | None = None):
    """``(offset, shape_map)`` of the file (the map ``None`` in a file without one), or ``(None, None)`` when
    the file is not there. Refuses offsets for other rows."""
    path = (assets or assets_dir()) / FILE
    if not path.is_file():
        return None, None
    with np.load(path) as z:
        if not np.array_equal(z["landmark_ids"], landmark_ids):
            raise ValueError(f"{path.name} was measured for other landmark rows than this embedding's")
        return z["offset"].astype(np.float64), z["shape_map"].astype(np.float64) if "shape_map" in z else None


@torch.no_grad()
def residuals(model: LandmarkFlame, ids: np.ndarray, scene: Scene, ramp=(-0.2, 0.3)):
    """MediaPipe minus the model's landmarks on the true head, seen from the true cameras.

    Returns the difference in the image plane, in mm at the head ``(V, N, 2)``, the first two rows of each
    camera rotation ``(V, 2, 3)`` and the fit's visibility weight of each landmark ``(V, N)``.
    """
    dev, dt = model.mean.device, model.dtype
    rot = torch.as_tensor(scene.rotation, dtype=dt, device=dev)
    cam = torch.einsum("vij,nj->vni", rot, model.points(scene.shape, scene.expression))
    cam = cam + torch.as_tensor(scene.translation, dtype=dt, device=dev)[:, None]
    normals = torch.einsum("vij,nj->vni", rot, model.normals(scene.shape, scene.expression))
    focal = torch.tensor([focal_px(v.focal_35mm, *v.image_size) for v in scene.views], dtype=dt, device=dev)
    center = torch.tensor([v.image_size for v in scene.views], dtype=dt, device=dev) / 2
    seen = torch.as_tensor(np.stack([v.landmarks_px[ids, :2] for v in scene.views]), dtype=dt, device=dev)
    off = (seen - project(cam, focal[:, None, None], center[:, None])) * cam[..., 2:] / focal[:, None, None]
    return off, rot[:, :2], visibility(cam, normals, *ramp)


def measure_bias(model: LandmarkFlame, ids: np.ndarray, scenes: list[Scene]):
    """Least squares over all heads and views: the offset ``(N, 3)`` in mm, and the RMS difference per
    landmark ``(N,)`` before and after it.

    A view pins the two directions it sees, so several views together give all three. ``model`` must be
    without an offset of its own, or the result is what is left on top of it.
    """
    parts = [residuals(model, ids, scene) for scene in scenes]
    # (HV, N, 2), (HV, 2, 3), (HV, N)
    off, rows, weight = (torch.cat([p[k] for p in parts]) for k in range(3))
    normal = torch.einsum("hn,hki,hkj->nij", weight, rows, rows)
    rhs = torch.einsum("hn,hki,hnk->ni", weight, rows, off)
    offset = torch.linalg.solve(normal + 1e-6 * torch.eye(3, dtype=normal.dtype, device=normal.device), rhs)

    def rms(diff: torch.Tensor) -> np.ndarray:
        return torch.sqrt((diff.pow(2).sum(-1) * weight).sum(0) / weight.sum(0).clamp_min(1e-9)).cpu().numpy()

    return offset.cpu().numpy(), rms(off), rms(off - torch.einsum("hki,ni->hnk", rows, offset))


def learn_shape_map(fitted: np.ndarray, true: np.ndarray, n_in: int = 100, ridge: float = 0.1) -> np.ndarray:
    """Ridge regression of the true shape coefficients ``(H, n_out)`` on the fitted ones ``(H, K)``.

    MediaPipe follows a head's shape only in part, and its errors move the fit: on average the true head
    is a fixed linear function of the fitted one. Returns ``(n_in + 1, n_out)``, the constant in the last row.
    """
    x = np.concatenate([fitted[:, :n_in], np.ones((len(fitted), 1))], 1)
    penalty = ridge * len(x) * np.eye(n_in + 1)
    penalty[-1, -1] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ true)
