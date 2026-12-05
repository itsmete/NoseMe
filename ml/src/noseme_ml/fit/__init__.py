"""Multi-view FLAME fitting to MediaPipe landmarks.

The names below load on first use, so ``import noseme_ml.fit`` imports no torch. That keeps the numpy-only
parts (``fit.frame``, read by the export and the metrics) light.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "Fitter": "fitter",
    "LandmarkFlame": "landmark_model",
    "FitConfig": "multiview",
    "RawFit": "multiview",
    "fit_views": "multiview",
    "FitError": "observation",
    "ViewObservation": "observation",
    "FitResult": "result",
    "ViewCamera": "result",
    "finish": "result",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'noseme_ml.fit' has no attribute {name!r}")
    return getattr(import_module(f"noseme_ml.fit.{_EXPORTS[name]}"), name)
