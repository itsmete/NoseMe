"""What the API needs from a pipeline, real or fake (docs/ML_INTERFACE.md sections 2 and 3)."""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

SLOTS = ("front", "right45", "left45", "right90", "left90", "video")
REQUIRED = ("front", "right45", "left45")
STAGES = ("qc", "landmarks", "fit", "nose", "texture", "tools", "export")
# All six slot keys, None when a slot is empty, and "extras": the extra photos in capture order (CaptureSet).
Inputs = dict[str, Path | list[Path] | None]


class PhotoRejectedError(Exception):
    """A required photo is missing or unusable. `qc` is the report (qc.schema.json), `ok` false."""

    def __init__(self, qc: dict):
        self.qc = qc
        super().__init__(" ".join(w["message"] for w in qc["warnings"] if w["severity"] == "error"))


class ReconstructionFailedError(Exception):
    """Any other failure. `message` is plain Turkish, safe to show. `stage` is None when unknown."""

    def __init__(self, stage: str | None, message: str):
        self.stage, self.message = stage, message
        super().__init__(message)


class Pipeline(Protocol):
    name: str  # "real" or "fake"

    def warmup(self) -> None: ...

    def fill_demo(self, demo_dir: Path) -> None:
        """Write the missing demo files (docs/API.md section 3.7), never half. Called once after warmup."""
        ...

    def check_photos(self, inputs: Inputs) -> dict:
        """The QC report (qc.schema.json). An empty required slot gives a `missing_photo` error."""
        ...

    def reconstruct(self, inputs: Inputs, out_dir: Path, on_progress: Callable[[str, float], None]) -> None:
        """Write the output folder into out_dir. Raises PhotoRejectedError or ReconstructionFailedError.

        `on_progress(stage, fraction)` may raise to cancel: reconstruct stops and re-raises that exception.
        """
        ...
