"""NoseMe ML pipeline."""

from typing import TYPE_CHECKING, Any

from noseme_ml.types import CaptureSet, PhotoRejected, QCReport, ReconstructionError, ReconstructionResult

if TYPE_CHECKING:
    from noseme_ml.pipeline import reconstruct, warmup
    from noseme_ml.qc import check_photos

__version__ = "0.1.0"

__all__ = [
    "CaptureSet",
    "PhotoRejected",
    "QCReport",
    "ReconstructionError",
    "ReconstructionResult",
    "check_photos",
    "reconstruct",
    "warmup",
]


def __getattr__(name: str) -> Any:
    # Loaded on first use: the QC module pulls in OpenCV, and `python -m noseme_ml.doctor` must start
    # even when that import is broken.
    if name == "check_photos":
        from noseme_ml.qc import check_photos

        return check_photos
    if name in ("warmup", "reconstruct"):
        from noseme_ml import pipeline  # loads torch only when warmup runs

        return getattr(pipeline, name)
    raise AttributeError(f"module 'noseme_ml' has no attribute {name!r}")
