"""The seam of the fit stage: ``fit_head`` turns the photo observations into a head.

``fit_head`` runs #7's ``Fitter`` and returns its ``FitResult``. ``HeadFit`` has the same field names,
shapes and units (see #73), so a test can stand in for the fit with a plain mean head. A
``FitError(view, message)`` raised here becomes a ``ReconstructionError`` that names the photo, in the fit
stage.

With ``NOSEME_SHAPE=smirk`` the face shape comes from SMIRK instead (``fit.smirk``): ``smirk_head`` gives the
head of the front photo and ``fit_given_head`` fits only the cameras, the focal length and the expression to
it. The result has the same fields, so the later stages do not know the difference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

FIT_VERSION = "multi-view landmark fit v1"  # report.json versions.fit
SHAPE_FROM_FIT = "multi-view landmark fit (FLAME 2023 shape)"  # report.json versions.shape, the default

log = logging.getLogger(__name__)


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


def warm_smirk() -> None:
    """Load SMIRK and its fitter at warmup when ``NOSEME_SHAPE=smirk``; nothing otherwise, never an error."""
    import noseme_ml.fit.smirk as smirk

    if smirk.get_smirk() is None:
        return
    from noseme_ml.fit import Fitter

    try:
        Fitter.load_for_given_shape().warmup()
    except Exception as error:  # noqa: BLE001 - a warmup that fails costs time later, not the request
        log.warning("SMIRK: the warmup fit failed: %r", error)


def smirk_head(rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray | None:
    """SMIRK's neutral head for the front photo, (5023, 3) mm in the FLAME frame.

    ``None`` when ``NOSEME_SHAPE`` is not ``smirk``, when SMIRK is not on this machine or when it fails on
    this photo: the caller then uses ``fit_head``.
    """
    import noseme_ml.fit.smirk as smirk

    model = smirk.get_smirk()
    if model is None:
        return None
    try:
        return model.head(rgb, landmarks_px)[1]
    except Exception as error:  # noqa: BLE001 - the landmark fit still works
        log.warning("SMIRK failed on this photo (%r). Using the landmark fit's shape.", error)
        return None


def fit_given_head(views: list, head_mm: np.ndarray):
    """The cameras, the focal length and the expression for a head whose shape is given. A ``FitResult``."""
    from noseme_ml.fit import Fitter

    return Fitter.load_for_given_shape().fit_given(views, head_mm)
