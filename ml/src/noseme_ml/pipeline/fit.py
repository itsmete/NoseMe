"""The seam of the fit stage: ``fit_head`` turns the photo observations into a head.

``fit_head`` runs #7's ``Fitter`` and returns its ``FitResult``. ``HeadFit`` has the same field names,
shapes and units (see #73), so a test can stand in for the fit with a plain mean head. A
``FitError(view, message)`` raised here becomes a ``ReconstructionError`` that names the photo, in the fit
stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FIT_VERSION = "multi-view landmark fit v1"  # report.json versions.fit


@dataclass(frozen=True)
class HeadFit:
    """The fields of #7's ``FitResult`` that the pipeline reads. ``None`` means "not measured"."""

    vertices_mm: np.ndarray  # (5023, 3) contract head frame, FLAME vertex order, scale already applied
    scale: float = 1.0
    iris: Any = None  # IrisScale(factor, n_eyes, spread)
    cameras: tuple = ()  # one ViewCamera per view, in the order of the observations
    rmse_px: np.ndarray | None = None  # (n_views,) landmark error in pixels
    pitch_deg: float | None = None
    focal_factor: float = 1.0


def fit_head(views: list, models: Any) -> HeadFit:
    """``views`` are ``ViewObservation``s. ``models`` is not read: the Fitter holds its own FLAME."""
    from noseme_ml.fit import Fitter  # here, so that importing the pipeline loads no torch

    return Fitter.load().fit(views)


def place_views(fit: Any, views: list) -> list:
    """A camera on the fitted head for each ``ViewObservation`` that was not in the fit, or ``None``."""
    from noseme_ml.fit import Fitter

    return Fitter.load().place(fit, views)
