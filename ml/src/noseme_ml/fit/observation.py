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
    azimuth_deg: float | None = None  # where the camera stands (see camera.py), if the capture says so
