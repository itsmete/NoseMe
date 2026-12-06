"""Turn the raw fit into the product result: metric scale from the iris, then the contract head frame."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from noseme_ml.fit.frame import DEFAULT_ANCHORS, Anchors, head_frame
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.multiview import RawFit
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.scale import IrisScale, head_scale, iris_scale


@dataclass(frozen=True)
class ViewCamera:
    """``x_cam = rotation @ x_head + translation`` (mm, OpenCV axes) with the head in the contract frame."""

    rotation: np.ndarray
    translation: np.ndarray
    focal_px: float
    center_px: tuple[float, float]
    image_size: tuple[int, int]
    azimuth_deg: float
    rmse_px: float


@dataclass
class FitResult:
    vertices_mm: np.ndarray  # (5023, 3) in the contract head frame
    shape: np.ndarray  # FLAME identity coefficients (before the scale factor)
    expression: np.ndarray
    scale: float  # uniform factor applied to the FLAME head, 1.0 when the iris gave nothing usable
    iris: IrisScale
    cameras: list[ViewCamera]
    pitch_deg: float  # how far the head frame is tilted from the FLAME rest frame (about X)
    focal_factor: float = (
        1.0  # the fitted focal length over the EXIF (or default) one, the same in every view
    )
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def rmse_px(self) -> np.ndarray:
        return np.array([c.rmse_px for c in self.cameras])


def finish(
    raw: RawFit,
    views: list[ViewObservation],
    model: LandmarkFlame,
    landmark_ids: np.ndarray,
    eyeballs: dict[str, np.ndarray],
    anchors: Anchors = DEFAULT_ANCHORS,
    neutral: bool = False,
    size: float = 1.0,
) -> FitResult:
    """``eyeballs`` maps ``"left"`` and ``"right"`` to the FLAME eyeball vertex numbers (the masks).

    ``neutral``: the vertices are the head without the fitted expression (which still placed the cameras), in
    the same frame. ``size``: a fixed factor on the iris scale (on ``scale``, the vertices and the cameras).
    """
    t0 = time.perf_counter()
    dev = model.mean.device
    shape, expr = raw.shape.to(dev), raw.expression.to(dev)
    verts = model.vertices(shape, expr).cpu().numpy()
    pts = model.points(shape, expr).cpu().numpy()
    row = {int(m): i for i, m in enumerate(landmark_ids)}

    centers = {side: verts[idx].mean(0) for side, idx in eyeballs.items()}
    radius = float(
        np.mean([np.linalg.norm(verts[eyeballs[s]] - centers[s], axis=1).mean() for s in eyeballs])
    )
    iris = iris_scale(
        [v.landmarks_px for v in views],
        raw.focal_px,
        raw.rotation,
        raw.translation,
        raw.azimuth_deg,
        centers,
        radius,
    )
    scale = head_scale(iris) * size

    frame_rot, origin = head_frame(verts, pts[row[anchors.lid_left]], pts[row[anchors.lid_right]], anchors)
    shown = model.vertices(shape, torch.zeros_like(expr)).cpu().numpy() if neutral else verts
    framed = scale * (shown - origin) @ frame_rot.T
    cameras = [
        ViewCamera(
            rotation=raw.rotation[i] @ frame_rot.T,
            translation=scale * (raw.rotation[i] @ origin + raw.translation[i]),
            focal_px=float(raw.focal_px[i]),
            center_px=(view.image_size[0] / 2, view.image_size[1] / 2),
            image_size=view.image_size,
            azimuth_deg=float(raw.azimuth_deg[i]),
            rmse_px=float(raw.rmse_px[i]),
        )
        for i, view in enumerate(views)
    ]
    pitch = float(np.degrees(np.arcsin(np.clip(frame_rot[2, 1], -1, 1))))
    return FitResult(
        vertices_mm=framed,
        shape=raw.shape.cpu().numpy(),
        expression=raw.expression.cpu().numpy(),
        scale=scale,
        iris=iris,
        cameras=cameras,
        pitch_deg=pitch,
        focal_factor=float(np.exp(raw.log_focal)),
        timings={**raw.timings, "finish": time.perf_counter() - t0},
    )
