"""The seam of the fit stage: ``fit_head`` turns the photo observations into a head.

``fit_head`` runs #7's ``Fitter`` and returns its ``FitResult``. ``HeadFit`` has the same field names,
shapes and units (see #73), so a test can stand in for the fit with a plain mean head. A
``FitError(view, message)`` raised here becomes a ``ReconstructionError`` that names the photo, in the fit
stage.

When SMIRK's files are here the face shape comes from SMIRK instead (``fit.smirk``; ``NOSEME_SHAPE``, see
``doctor.shape_mode``): ``smirk_head`` gives the head of the front photo and ``fit_given_head`` fits only the
cameras, the focal length and the expression to it. The result has the same fields, so the later stages do not
know the difference. When VGGT's files are here too (the shape ``vggt``, the default then), ``vggt_head``
refines SMIRK's head with VGGT's 3D points of the face (``fit.vggt``) before that fit, and the head comes out
neutral with the size factor ``fit.vggt.SIZE_FACTOR``.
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
    """Load SMIRK and its fitter at warmup when the shape is ``smirk``, and VGGT too when it is ``vggt``;
    nothing otherwise, never an error."""
    import noseme_ml.fit.smirk as smirk
    import noseme_ml.fit.vggt as vggt

    if smirk.get_smirk() is None:
        return
    points = vggt.get_vggt()  # about 2.9 GB more on the GPU, only when the shape is vggt
    from noseme_ml.fit import Fitter

    try:
        Fitter.load_for_given_shape().warmup()
        if points is not None:
            points.warmup(Fitter.load())  # the fit to VGGT's points pays its CUDA start-up here
    except Exception as error:  # noqa: BLE001 - a warmup that fails costs time later, not the request
        log.warning("SMIRK: the warmup fit failed: %r", error)


def smirk_head(rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray | None:
    """SMIRK's neutral head for the front photo, (5023, 3) mm in the FLAME frame.

    ``None`` when the shape is ``fit``, when SMIRK is not on this machine or when it fails on this photo: the
    caller then uses ``fit_head``.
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


def vggt_head(head_mm: np.ndarray, images: dict, views: list, observations: list) -> np.ndarray | None:
    """SMIRK's head ``head_mm`` refined by VGGT's points of the front and 45 degree photos, (5023, 3) mm.

    ``None`` when the shape is not ``vggt``, when VGGT is not on this machine or when it fails on these
    photos: the caller then uses SMIRK's head as it is.
    """
    import noseme_ml.fit.vggt as vggt

    model = vggt.get_vggt()
    if model is None:
        return None
    shown = [v for v in vggt.VIEWS if v in views and v in images]  # the front, and the 45s that are there
    try:
        from noseme_ml.fit import Fitter

        photos = [(images[v], observations[views.index(v)].landmarks_px) for v in shown]
        return model.refine(smirk_mean(head_mm, photos), photos, Fitter.load())
    except Exception as error:  # noqa: BLE001 - SMIRK's head still works
        log.warning("VGGT failed on these photos (%r). Using SMIRK's head as it is.", error)
        return None


def smirk_mean(head_mm: np.ndarray, photos: list) -> np.ndarray:
    """SMIRK's head of the mean of its shapes in ``photos`` (the front, then the 45s): the centre of the fit
    to VGGT's points. On NoW it is better than the front photo's alone (0.818 against 0.833 mm). A photo SMIRK
    fails on is left out; ``head_mm``, the front photo's head, when no other photo is there."""
    import noseme_ml.fit.smirk as smirk

    model = smirk.get_smirk()
    if model is None or len(photos) < 2:
        return head_mm
    shapes = []
    for rgb, landmarks_px in photos:
        try:
            shapes.append(model.shape(rgb, landmarks_px))
        except Exception as error:  # noqa: BLE001 - the other photos still make the mean
            log.warning("SMIRK failed on one of the photos (%r). It is left out of the mean.", error)
    return model.vertices(np.mean(shapes, axis=0)) if shapes else head_mm


def fit_given_head(views: list, head_mm: np.ndarray, vggt: bool = False):
    """The cameras, the focal length and the expression for a head whose shape is given. A ``FitResult``.

    ``vggt``: the head is one ``vggt_head`` made. The result is then that head without the fitted expression
    (it only helps to place the cameras) and its iris scale times ``fit.vggt.SIZE_FACTOR``.
    """
    from noseme_ml.fit import Fitter

    fitter = Fitter.load_for_given_shape()
    if not vggt:
        return fitter.fit_given(views, head_mm)
    from noseme_ml.fit.vggt import SIZE_FACTOR

    return fitter.fit_given(views, head_mm, neutral=True, size=SIZE_FACTOR)
