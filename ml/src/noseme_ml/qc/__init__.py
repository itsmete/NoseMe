"""Photo QC: landmarks, head pose, quality measurements and warnings (``check_photos``).

Light on import: ``noseme_ml.qc.messages`` loads this file first, and the API imports that without OpenCV
or MediaPipe. The names below are loaded from ``check`` and ``settings`` on first access.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from noseme_ml.qc.check import CaptureAnalysis, analyze_capture, check_photos
    from noseme_ml.qc.settings import SETTINGS, QCSettings

__all__ = ["SETTINGS", "CaptureAnalysis", "QCSettings", "analyze_capture", "check_photos"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = "settings" if name in ("SETTINGS", "QCSettings") else "check"
        return getattr(importlib.import_module(f"noseme_ml.qc.{module}"), name)
    raise AttributeError(f"module 'noseme_ml.qc' has no attribute {name!r}")
