"""Metric scale from the iris. Photos fix the head only up to size: a bigger head farther away looks the same.

An adult iris is 11.7 mm wide (+-0.5 mm, about 4 percent, ``docs/RESEARCH.md`` section 3), and its width in
pixels gives its distance from the camera, ``z = focal * 11.7 / width``. The fit knows where its own eyes are.
The ratio of the two depths is the factor by which the head (and its distance) must grow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IRIS_DIAMETER_MM = 11.7
IRIS_RADIUS_MM = IRIS_DIAMETER_MM / 2
# MediaPipe iris rings, four points around the pupil in order, so opposite points are (0, 2) and (1, 3).
MIN_IRIS_PX = 12.0  # a smaller iris is a few pixels of noise away from any size: do not read it
IRIS_RING = {"right": (469, 470, 471, 472), "left": (474, 475, 476, 477)}


@dataclass(frozen=True)
class IrisScale:
    factor: float  # median of the per-eye depth ratios; 1.0 when there was nothing usable
    n_eyes: int  # how many eye measurements went in
    spread: float  # std of the ratios, a measure of how much to trust the factor


def iris_diameter_px(landmarks_px: np.ndarray, side: str) -> float:
    """Iris width in pixels: mean of the two diameters, or the longer one when a turned head squeezes one."""
    a, b, c, d = (landmarks_px[i, :2] for i in IRIS_RING[side])
    first, second = np.linalg.norm(a - c), np.linalg.norm(b - d)
    return float(
        (first + second) / 2 if min(first, second) > 0.85 * max(first, second) else max(first, second)
    )


def iris_scale(
    landmarks_px: list[np.ndarray],
    focal_px: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    azimuth_deg: np.ndarray,
    eye_centers: dict[str, np.ndarray],
    eye_radius: float,
    max_azimuth: float = 50.0,
) -> IrisScale:
    """Depth ratio over the views that see both eyes. ``eye_centers`` are the fit's eyeball centers (mm)."""
    # The iris is a disc facing forward (+Z), a little proud of the eyeball center.
    forward = np.sqrt(max(eye_radius**2 - IRIS_RADIUS_MM**2, 0.0))
    ratios = []
    for i, points in enumerate(landmarks_px):
        if abs(azimuth_deg[i]) > max_azimuth:
            continue
        for side, center in eye_centers.items():
            width = iris_diameter_px(points, side)
            if width < MIN_IRIS_PX:  # a blink, a miss, or a face too small in the photo
                continue
            z_model = (rotation[i] @ (center + np.array([0.0, 0.0, forward])) + translation[i])[2]
            ratios.append(focal_px[i] * IRIS_DIAMETER_MM / width / z_model)
    if not ratios:
        return IrisScale(1.0, 0, 0.0)
    return IrisScale(float(np.median(ratios)), len(ratios), float(np.std(ratios)))


# The fit's own head size comes from the FLAME shape prior: adult head sizes differ by about 4 percent.
# An iris is 11.7 mm +-4 percent. Two independent 4 percent estimates are averaged by inverse variance,
# so the iris moves the size about halfway, less when its per-eye readings disagree.
HEAD_SIZE_SD = 0.04
IRIS_SD = 0.04


def iris_weight(iris: IrisScale) -> float:
    """Share of the iris factor (in the log) that goes into the head scale: 0 with no reading, at most 0.5."""
    if iris.n_eyes == 0:
        return 0.0
    noise = IRIS_SD**2 + iris.spread**2 / iris.n_eyes
    return HEAD_SIZE_SD**2 / (HEAD_SIZE_SD**2 + noise)


# An iris factor outside this range is a bad reading, not a big head: it is ignored, not clipped.
SCALE_LIMITS = (0.85, 1.15)


def head_scale(iris: IrisScale) -> float:
    """Factor to apply to the fitted head: the iris factor, shrunk toward 1 by ``iris_weight``, or 1.0."""
    if iris.n_eyes == 0 or not SCALE_LIMITS[0] <= iris.factor <= SCALE_LIMITS[1]:
        return 1.0
    return float(iris.factor ** iris_weight(iris))
