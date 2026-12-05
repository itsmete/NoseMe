"""Error measurements for heads, in millimeters. Numpy arrays in, millimeters out, no torch.

One home for the numbers that #7 (fit) and #6 (the harness) both report, so the proof and EVAL.md agree.

Rules, agreed with the ML orchestrator:
- Heads are ``(V, 3)`` vertex arrays in mm, or ``(N, V, 3)`` for N heads. Prediction and truth share topology.
- A region is a vertex index array, such as ``masks["face"]`` or ``masks["nose"]`` from ``FLAME_masks.pkl``.
- Alignment is an explicit argument: ``"none"`` or ``"rigid"`` (rotation and translation, never scale: the mm
  error is the point). Rigid alignment is fitted on ``align_on`` (default all vertices), per head.
- Every metric returns a ``Stat``: mean, median and 95th percentile.
- Landmark measurements follow ``docs/ML_INTERFACE.md`` section 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Align = Literal["none", "rigid"]


@dataclass(frozen=True)
class Stat:
    mean: float
    median: float
    p95: float

    @classmethod
    def of(cls, values: np.ndarray) -> Stat:
        v = np.asarray(values, dtype=np.float64).ravel()
        return cls(float(v.mean()), float(np.median(v)), float(np.percentile(v, 95)))


@dataclass(frozen=True)
class NoseLandmarks:
    """FLAME vertex numbers of the points the nose measurements need (names as in the landmarks contract)."""

    pronasale: int
    alar_crease_left: int  # +X side, the person's left
    alar_crease_right: int

    @classmethod
    def from_mean(cls, mean_vertices: np.ndarray, nose: np.ndarray) -> NoseLandmarks:
        """A first guess on the mean head: the most forward nose vertex, and the widest nose vertex each side.

        The widest vertices stand in for the alar creases until annotated indices exist.
        """
        return cls(
            pronasale=int(nose[mean_vertices[nose, 2].argmax()]),
            alar_crease_left=int(nose[mean_vertices[nose, 0].argmax()]),
            alar_crease_right=int(nose[mean_vertices[nose, 0].argmin()]),
        )


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch: proper rotation ``R`` and shift ``t`` minimizing ``|source @ R.T + t - target|``. No scale."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - mu_s).T @ (target - mu_t))
    rot = (u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt).T
    return rot, mu_t - rot @ mu_s


def aligned(
    pred: np.ndarray, truth: np.ndarray, align: Align, align_on: np.ndarray | None = None
) -> np.ndarray:
    """``pred`` as is, or moved rigidly onto ``truth`` (fitted on the vertices ``align_on``), head by head."""
    if align == "none":
        return pred
    if align != "rigid":
        raise ValueError(f"align must be 'none' or 'rigid', not {align!r}")
    if pred.ndim == 3:
        return np.stack([aligned(p, t, align, align_on) for p, t in zip(pred, truth, strict=True)])
    on = slice(None) if align_on is None else align_on
    rot, shift = rigid_fit(pred[on], truth[on])
    return pred @ rot.T + shift


def vertex_error(
    pred: np.ndarray,
    truth: np.ndarray,
    region: np.ndarray | None = None,
    align: Align = "none",
    align_on: np.ndarray | None = None,
) -> Stat:
    """Distance (mm) between matching vertices of ``region`` (default all), over all vertices of all heads."""
    moved = aligned(pred, truth, align, align_on)
    index = slice(None) if region is None else region
    return Stat.of(np.linalg.norm(moved[..., index, :] - truth[..., index, :], axis=-1))


def tip_projection(vertices: np.ndarray, nose: NoseLandmarks) -> np.ndarray:
    """Distance from the alar-crease midpoint to the pronasale along Z (mm), per head; positive if it protrudes."""
    creases = (vertices[..., nose.alar_crease_left, 2] + vertices[..., nose.alar_crease_right, 2]) / 2
    return vertices[..., nose.pronasale, 2] - creases


def alar_base_width(vertices: np.ndarray, nose: NoseLandmarks) -> np.ndarray:
    """Distance between the two alar creases, per head (mm)."""
    return np.linalg.norm(
        vertices[..., nose.alar_crease_left, :] - vertices[..., nose.alar_crease_right, :], axis=-1
    )


def nose_errors(
    pred: np.ndarray,
    truth: np.ndarray,
    nose: NoseLandmarks,
    align: Align = "none",
    align_on: np.ndarray | None = None,
) -> dict[str, Stat]:
    """Error of the nose measurements, over heads: pronasale position, tip projection and alar base width."""
    moved = aligned(pred, truth, align, align_on)
    return {
        "pronasale": Stat.of(
            np.linalg.norm(moved[..., nose.pronasale, :] - truth[..., nose.pronasale, :], axis=-1)
        ),
        "tip_projection": Stat.of(np.abs(tip_projection(moved, nose) - tip_projection(truth, nose))),
        "alar_base_width": Stat.of(np.abs(alar_base_width(moved, nose) - alar_base_width(truth, nose))),
    }
