"""The seam of the fit stage: ``fit_head`` turns the photo observations into a head.

Today it is a stub that returns the FLAME mean head. #7's ``Fitter`` replaces the body of ``fit_head`` and
nothing else: ``HeadFit`` has the field names, shapes and units of #7's ``FitResult`` (see #73), so the
rest of the pipeline reads a ``FitResult`` as it is. A ``FitError(view, message)`` raised here becomes a
``ReconstructionError`` that names the photo, in the fit stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FIT_VERSION = "stub: FLAME mean head"  # report.json versions.fit; the real fit says its own


@dataclass(frozen=True)
class HeadFit:
    """The fields of #7's ``FitResult`` that the pipeline reads. ``None`` means "not measured"."""

    vertices_mm: np.ndarray  # (5023, 3) contract head frame, FLAME vertex order, scale already applied
    scale: float = 1.0
    iris: Any = None  # IrisScale(factor, n_eyes, spread)
    cameras: tuple = ()  # one ViewCamera per view, in the order of the observations
    rmse_px: np.ndarray | None = None  # (n_views,) landmark error in pixels
    pitch_deg: float | None = None


def fit_head(views: list, models: Any) -> HeadFit:
    """STUB. ``views`` are ``ViewObservation``s. #7: ``return Fitter.load().fit(views)`` (import inside)."""
    return HeadFit(vertices_mm=models.mean_head_mm)
