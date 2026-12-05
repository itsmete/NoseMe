"""What one photo tells the fitter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class FitError(Exception):
    """A view cannot be fitted, for example no azimuth explains its landmarks."""

    def __init__(self, view: int, message: str):
        super().__init__(f"view {view}: {message}")
        self.view = view


@dataclass(frozen=True)
class ViewObservation:
    landmarks_px: np.ndarray  # (>= 468, 2 or 3): MediaPipe landmarks, x right and y down in pixels
    image_size: tuple[int, int]  # width, height
    focal_35mm: float | None = None  # EXIF; None means the phone default
    azimuth_deg: float | None = None  # where the camera stands (see camera.py): QC's measured head yaw
    azimuth_fallback_deg: float | None = None  # the capture slot's angle, tried if the first hint fits badly

    def __post_init__(self):
        shape = np.shape(self.landmarks_px)
        if len(shape) != 2 or shape[0] < 468 or shape[1] not in (2, 3):
            raise ValueError(f"landmarks_px must be (468 or more, 2 or 3), got {shape}")
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError(f"image_size must be (width, height) in pixels, got {self.image_size}")
