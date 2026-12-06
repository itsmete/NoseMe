"""Cameras for photos that did not shape the head: each is posed on the fitted head by its own landmarks.

The slot photos fit the shape. An extra photo or a video frame gets a camera from the same pose search the
fit starts with (``init.initial_pose``), run on the fitted head instead of the mean one, so it is placed by
the angle its landmarks show. On rendered heads with a known shape, extras inside the shape fit made the
head worse (face error 3.3 mm with 3 photos, 4.4 mm with 11 more), and a camera posed this way is as
accurate as one from the joint fit (yaw 4.9 against 4.6 degrees, pitch 3.8 against 4.3).
"""

from __future__ import annotations

import numpy as np
import torch

from noseme_ml.fit.camera import focal_px
from noseme_ml.fit.init import azimuth_of, initial_pose
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.result import ViewCamera
from noseme_ml.fit.weights import static_weights, visibility


def place_views(
    vertices_mm: np.ndarray,
    focal_factor: float,
    views: list[ViewObservation],
    corners: np.ndarray,
    bary: np.ndarray,
    landmark_ids: np.ndarray,
    oval_weight: float = 0.3,
) -> list[ViewCamera | None]:
    """One camera per view on the head ``vertices_mm`` (contract frame), ``None`` where no pose fits.

    ``corners`` ``(N, 3)`` and ``bary`` ``(N, 3)`` say where each landmark sits on the mesh, ``landmark_ids``
    are their MediaPipe numbers. ``focal_factor`` is the fit's focal length over the EXIF (or default) one.
    """
    triangle = vertices_mm[corners]
    points = (triangle * bary[:, :, None]).sum(1)
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)
    outline = static_weights(landmark_ids, oval_weight)
    cameras: list[ViewCamera | None] = []
    for view in views:
        width, height = view.image_size
        focal = focal_px(view.focal_35mm, width, height) * focal_factor
        seen = np.asarray(view.landmarks_px, dtype=np.float64)[landmark_ids, :2]
        hints = (view.azimuth_deg, view.azimuth_fallback_deg)
        guess = initial_pose(points, normals, seen, outline, focal, width / 2, height / 2, *hints)
        if guess is None:
            cameras.append(None)
            continue
        cam = points @ guess.rotation.T + guess.translation
        facing = visibility(torch.as_tensor(cam), torch.as_tensor(normals @ guess.rotation.T), 0.2, 0.5)
        clear = (facing.numpy() > 0.5) & (outline == 1)
        miss = cam[:, :2] / cam[:, 2:] * focal + (width / 2, height / 2) - seen
        rmse = float(np.sqrt((miss[clear] ** 2).sum(1).mean())) if clear.any() else float("nan")
        azimuth = azimuth_of(guess.rotation, guess.translation)
        size = (width / 2, height / 2), (width, height)
        cameras.append(ViewCamera(guess.rotation, guess.translation, focal, *size, azimuth, rmse))
    return cameras
