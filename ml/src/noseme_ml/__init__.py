"""NoseMe ML pipeline."""

from typing import TYPE_CHECKING, Any

from noseme_ml.types import CaptureSet, PhotoRejected, QCReport, ReconstructionError

if TYPE_CHECKING:
    from noseme_ml.pipeline import warmup
    from noseme_ml.qc import check_photos

__version__ = "0.1.0"

__all__ = [
    "CaptureSet",
    "PhotoRejected",
    "QCReport",
    "ReconstructionError",
    "check_photos",
    "warmup",
]


def __getattr__(name: str) -> Any:
    # Loaded on first use: the QC module pulls in OpenCV, and `python -m noseme_ml.doctor` must start
    # even when that import is broken.
    if name == "check_photos":
        from noseme_ml.qc import check_photos

        return check_photos
    if name == "warmup":
        from noseme_ml.pipeline import warmup  # loads torch only when it runs

        return warmup
    raise AttributeError(f"module 'noseme_ml' has no attribute {name!r}")
