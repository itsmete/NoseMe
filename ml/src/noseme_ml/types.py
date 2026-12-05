"""Shared types of the Python API (``docs/ML_INTERFACE.md`` section 2) and the QC report (``qc.schema.json``).

The report models mirror ``shared/contracts/qc.schema.json`` field by field, and ``model_dump()`` leaves
out every ``None``, so the dump validates against the schema as it is.

Views: ``right45`` shows the person's right cheek, ``left45`` the left cheek. ``yaw_deg``, ``pitch_deg`` and
``roll_deg`` say where the camera stands around the head (``docs/ML_INTERFACE.md`` section 2): yaw follows
the azimuth of ``views.json``, negative when the person's right side faces the camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

View = Literal["front", "right45", "left45", "right90", "left90"]
QCView = Literal["front", "right45", "left45", "right90", "left90", "video", "extra"]
Severity = Literal["error", "warning", "info"]
WarningCode = Literal[
    "missing_photo",
    "unsupported_file",
    "no_face",
    "wrong_pose",
    "multiple_faces",
    "swapped_sides",
    "blurry",
    "too_dark",
    "too_bright",
    "uneven_light",
    "face_too_small",
    "low_resolution",
    "not_neutral",
    "glasses",
    "forehead_covered",
    "video_unusable",
    "extra_no_face",
    "extra_duplicate",
]

PHOTO_VIEWS: tuple[View, ...] = ("front", "right45", "left45", "right90", "left90")
REQUIRED_VIEWS: tuple[View, ...] = ("front", "right45", "left45")

# A JSON number: NaN and infinity would not be valid JSON.
Number = Annotated[float, Field(allow_inf_nan=False)]


class CaptureSet(BaseModel):
    """The input paths of one person. Every slot may be empty: ``check_photos`` reports the gaps."""

    model_config = ConfigDict(extra="forbid")

    front: Path | None = None
    right45: Path | None = None
    left45: Path | None = None
    right90: Path | None = None
    left90: Path | None = None
    video: Path | None = None
    extras: list[Path] = []  # optional photos from any angle; each one's angle is measured, not declared

    def photos(self) -> dict[View, Path | None]:
        """The five photo slots in contract order, empty ones as ``None``."""
        return {view: getattr(self, view) for view in PHOTO_VIEWS}


class _Report(BaseModel):
    """Base of the report models: no unknown fields, and ``None`` fields are left out of every dump."""

    model_config = ConfigDict(extra="forbid")

    @model_serializer(mode="wrap")
    def _drop_none(self, handler: Any) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class QCPhoto(_Report):
    view: QCView
    extra_index: int | None = None  # for view "extra": its 0-based place in ``CaptureSet.extras``
    face_found: bool
    yaw_deg: Number | None = None
    pitch_deg: Number | None = None
    roll_deg: Number | None = None
    blur_score: Number | None = None
    brightness: Number | None = None
    face_fraction: Number | None = None
    neutral_score: Number | None = None
    width: int | None = None
    height: int | None = None


class QCWarning(_Report):
    code: WarningCode
    severity: Severity
    view: QCView | None = None
    extra_index: int | None = None
    message: str
    params: dict[str, str | float | int] | None = None


class QCReport(_Report):
    version: Literal["1.0"] = "1.0"
    ok: bool
    photos: list[QCPhoto]
    warnings: list[QCWarning]

    @classmethod
    def build(cls, photos: list[QCPhoto], warnings: list[QCWarning]) -> QCReport:
        """A report whose ``ok`` follows the warnings."""
        return cls(ok=not any(w.severity == "error" for w in warnings), photos=photos, warnings=warnings)

    @model_validator(mode="after")
    def _ok_follows_errors(self) -> QCReport:
        if self.ok == any(w.severity == "error" for w in self.warnings):
            raise ValueError("ok must be false exactly when a warning has severity error")
        return self


class PhotoRejected(Exception):
    """A required photo is unusable: some warning of the report has severity ``error``."""

    def __init__(self, qc_report: QCReport):
        self.qc_report = qc_report
        super().__init__(" ".join(w.message for w in qc_report.warnings if w.severity == "error"))


class ReconstructionError(Exception):
    """Any other failure. ``message`` is plain Turkish and safe to show to the user."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class ReconstructionResult:
    """What ``reconstruct`` returns: the folder, the names of its files and the milliseconds per stage."""

    out_dir: Path
    files: list[str]
    stage_ms: dict[str, float]
