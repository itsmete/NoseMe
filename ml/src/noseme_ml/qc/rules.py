"""From measurements to warnings: which codes one photo earns, and with which severity.

Yaw sign (same as ``views.json``): ``yaw_deg`` is the view's azimuth. Negative means the person's right
side faces the camera: ``right45`` is about -45, ``right90`` about -90, ``left45`` about +45,
``left90`` about +90, ``front`` about 0. A photo is ``wrong_pose`` only when its yaw is clearly off.
Errors in optional slots are only warnings, so an extra profile photo never blocks a capture. A profile
where MediaPipe finds no face is expected and gets no warning (the nose step uses the outline).

Not checked, on purpose: ``glasses`` and ``forehead_covered``. Face parsing is too slow for QC, and a
landmark and color heuristic could not be checked without real photos, so it would only guess.
"""

from __future__ import annotations

from noseme_ml.landmarks import FaceDetection
from noseme_ml.qc.messages import TABLE, make_warning
from noseme_ml.qc.metrics import Metrics
from noseme_ml.qc.settings import SETTINGS, QCSettings
from noseme_ml.types import QCWarning, Severity, View, WarningCode


def severity_for(code: WarningCode, view: View, settings: QCSettings = SETTINGS) -> Severity:
    default = TABLE[code][0]
    if default == "error" and view not in settings.required and code in settings.optional_downgraded:
        return settings.optional_severity
    return default


def photo_warnings(
    view: View,
    opened: bool,
    detection: FaceDetection | None,
    metrics: Metrics | None,
    settings: QCSettings = SETTINGS,
) -> list[QCWarning]:
    """Warnings of one photo that sits in ``view``. ``opened`` is False when the file could not be read."""

    def warn(code: WarningCode, **params: str | float | int) -> QCWarning:
        return make_warning(code, view, severity_for(code, view, settings), **params)

    if not opened:
        return [warn("unsupported_file")]
    if detection is None or metrics is None:
        return [] if view in settings.profile_views else [warn("no_face")]

    m, found = metrics, []
    if detection.num_faces > 1:
        found.append(warn("multiple_faces"))
    expected = dict(settings.expected_yaw)[view]
    if abs(m.yaw_deg - expected) > dict(settings.yaw_tolerance)[view]:
        # Shown relative to the expected side: a negative number means the head turned the wrong way.
        measured = abs(m.yaw_deg) if expected == 0 else m.yaw_deg * (1 if expected > 0 else -1)
        found.append(warn("wrong_pose", measured=round(measured), expected=round(abs(expected))))
    if m.blur_score < settings.min_blur_score:
        found.append(warn("blurry"))
    if m.p90_brightness < settings.min_p90_brightness:
        found.append(warn("too_dark"))
    if m.brightness > settings.max_mean_brightness or m.clipped_fraction > settings.max_clipped_fraction:
        found.append(warn("too_bright"))
    if abs(m.yaw_deg) <= settings.light_max_yaw and m.light_imbalance > settings.max_light_imbalance:
        found.append(warn("uneven_light"))
    if m.face_fraction < settings.min_face_fraction:
        found.append(warn("face_too_small"))
    if m.face_px < settings.min_face_px:
        found.append(warn("low_resolution"))
    if abs(m.yaw_deg) <= settings.expression_max_yaw and m.neutral_score < settings.min_neutral_score:
        found.append(warn("not_neutral"))
    return found
