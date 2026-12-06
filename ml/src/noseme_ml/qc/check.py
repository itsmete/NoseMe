"""``check_photos``: find the face in each photo, measure it, and turn the numbers into warnings.

Yaw sign (same as ``views.json``): ``yaw_deg`` is the view's azimuth. Negative means the person's right
side faces the camera: ``right45`` is about -45, ``right90`` about -90, ``left45`` about +45,
``left90`` about +90, ``front`` about 0 (``noseme_ml.landmarks.pose``; the rules are in ``rules.py``).

Extra photos (``CaptureSet.extras``) are measured the same way and listed with ``view`` ``"extra"``. One
without a face is ``extra_no_face``, one that shows the same view as a photo before it ``extra_duplicate``:
warnings only. ``CaptureAnalysis.extras`` says for each one whether the pipeline may use it.

An empty required slot is ``missing_photo``. Left and right photos of a pair that show the opposite sides
are fixed: ``swapped_sides`` (info), the report lists the corrected views, and ``analyze_capture`` also
returns the capture with the files in their right slots.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from noseme_ml.io import UnsupportedImageError, load_image
from noseme_ml.landmarks import FaceDetection, LandmarkDetector, get_detector
from noseme_ml.landmarks.pose import turn_between
from noseme_ml.qc.messages import make_warning
from noseme_ml.qc.metrics import Metrics, measure
from noseme_ml.qc.rules import input_reason, photo_warnings
from noseme_ml.qc.settings import SETTINGS, QCSettings
from noseme_ml.types import PHOTO_VIEWS, CaptureSet, QCPhoto, QCReport, QCView, QCWarning, View

PAIRS: tuple[tuple[View, View], ...] = (("right45", "left45"), ("right90", "left90"))


@dataclass
class _Photo:
    slot: View
    size: tuple[int, int] | None = None  # (width, height); None when the file did not open
    detection: FaceDetection | None = None
    metrics: Metrics | None = None
    view: View = "front"  # the view after swap correction


@dataclass(frozen=True)
class ExtraPhoto:
    found: Inspection
    reason: str | None  # why the pipeline leaves it out (a ``report.json`` reason code); None: usable


@dataclass(frozen=True)
class CaptureAnalysis:
    report: QCReport
    capture: CaptureSet  # the input with swapped slots exchanged
    metrics: dict[View, Metrics]  # per corrected view, only for photos with a face
    extras: tuple[ExtraPhoto, ...] = ()  # one per ``capture.extras``, in that order


@dataclass(frozen=True)
class Inspection:
    """What one photo file holds, whatever slot it sits in. Read-only: the cache hands the same one out."""

    size: tuple[int, int] | None = None  # (width, height); None when the file did not open
    focal_35mm: float | None = None
    detection: FaceDetection | None = None
    metrics: Metrics | None = None


CACHE_SIZE = 64  # inspections kept, in memory only: landmarks are face data and never go to disk
_CACHE: OrderedDict[tuple, Inspection] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _file_key(path: Path) -> tuple | None:
    """Changes when the file does. The inode tells a replaced file of the same size and time apart."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (os.path.realpath(path), stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _read_only(found: FaceDetection) -> FaceDetection:
    for array in (found.landmarks, found.transform):
        if array is not None:
            array.setflags(write=False)
    shapes = None if found.blendshapes is None else MappingProxyType(dict(found.blendshapes))
    return FaceDetection(found.num_faces, found.landmarks, found.transform, shapes)


def inspect_photo(path: Path, detector: LandmarkDetector, settings: QCSettings = SETTINGS) -> Inspection:
    """Size, face and metrics of one photo file. An unchanged file is not decoded or detected again."""
    file = _file_key(path)
    key = file and (*file, settings, detector)
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    try:
        image = load_image(path)
    except UnsupportedImageError:
        return Inspection()
    detection = _read_only(detector.detect(image.rgb, max_side=settings.max_side))
    metrics = measure(image.rgb, detection, settings) if detection.found else None
    found = Inspection((image.width, image.height), image.focal_35mm, detection, metrics)
    if key is not None and _file_key(path) == file:  # a file replaced while it was read is not kept
        with _CACHE_LOCK:
            _CACHE[key] = found
            while len(_CACHE) > CACHE_SIZE:
                _CACHE.popitem(last=False)
    return found


def _inspect(slot: View, path: Path, detector: LandmarkDetector, settings: QCSettings) -> _Photo:
    found = inspect_photo(path, detector, settings)
    return _Photo(slot, found.size, found.detection, found.metrics, view=slot)


def _swap_views(photos: dict[View, _Photo], settings: QCSettings) -> bool:
    """Exchange the views of a right/left pair whose measured sides are the wrong way round."""
    swapped = False
    for right, left in PAIRS:
        a, b = photos.get(right), photos.get(left)
        if a and b and a.metrics and b.metrics:
            if a.metrics.yaw_deg > settings.swap_min_yaw and b.metrics.yaw_deg < -settings.swap_min_yaw:
                a.view, b.view = left, right
                swapped = True
    return swapped


def _qc_photo(photo: _Photo | Inspection, view: QCView, extra_index: int | None = None) -> QCPhoto:
    width, height = photo.size if photo.size else (None, None)
    m = photo.metrics
    if m is None:
        return QCPhoto(view=view, extra_index=extra_index, face_found=False, width=width, height=height)
    return QCPhoto(
        view=view,
        extra_index=extra_index,
        face_found=True,
        yaw_deg=round(m.yaw_deg, 1) + 0.0,
        pitch_deg=round(m.pitch_deg, 1) + 0.0,
        roll_deg=round(m.roll_deg, 1) + 0.0,
        blur_score=round(m.blur_score, 1) + 0.0,
        brightness=round(m.brightness, 2) + 0.0,
        face_fraction=round(m.face_fraction, 2) + 0.0,
        neutral_score=round(m.neutral_score, 2) + 0.0,
        width=width,
        height=height,
    )


def analyze_capture(
    capture: CaptureSet, *, detector: LandmarkDetector | None = None, settings: QCSettings = SETTINGS
) -> CaptureAnalysis:
    """The QC report plus what later stages need: the capture with swapped slots fixed and the metrics."""
    detector = detector or get_detector()
    slots = {slot: path for slot, path in capture.photos().items() if path is not None}
    workers = max(1, min(8, len(slots) + len(capture.extras)))
    with ThreadPoolExecutor(max_workers=workers) as pool:  # decoding photos overlaps
        jobs = {slot: pool.submit(_inspect, slot, path, detector, settings) for slot, path in slots.items()}
        more = [pool.submit(inspect_photo, path, detector, settings) for path in capture.extras]
        photos = {slot: job.result() for slot, job in jobs.items()}
        extras = [job.result() for job in more]

    swapped = _swap_views(photos, settings)
    by_view = {p.view: p for p in photos.values()}
    warnings: list[QCWarning] = []
    if swapped:
        warnings.append(make_warning("swapped_sides"))
    report_photos: list[QCPhoto] = []
    for view in PHOTO_VIEWS:
        if view in by_view:
            report_photos.append(_qc_photo(by_view[view], view))
            p = by_view[view]
            warnings += photo_warnings(view, p.size is not None, p.detection, p.metrics, settings)
        elif view in settings.required:
            warnings.append(make_warning("missing_photo", view))

    shown = [p.detection for p in by_view.values() if p.metrics is not None]  # the views there are so far
    judged = []
    for i, found in enumerate(extras):
        reason = input_reason(found.size, found.detection, found.metrics, settings)
        if reason is None:
            if any(
                turn_between(found.detection.transform, d.transform) < settings.duplicate_deg for d in shown
            ):
                reason = "duplicate"
            else:
                shown.append(found.detection)
        judged.append(ExtraPhoto(found, reason))
        report_photos.append(_qc_photo(found, "extra", i))
        if reason in ("no_face", "duplicate"):
            warnings.append(make_warning(f"extra_{reason}", "extra", extra_index=i))

    paths = {view: slots[p.slot] for view, p in by_view.items()}
    fixed = CaptureSet(video=capture.video, extras=capture.extras, **paths)
    metrics = {view: p.metrics for view, p in by_view.items() if p.metrics is not None}
    return CaptureAnalysis(QCReport.build(report_photos, warnings), fixed, metrics, tuple(judged))


def check_photos(
    capture: CaptureSet, *, detector: LandmarkDetector | None = None, settings: QCSettings = SETTINGS
) -> QCReport:
    """QC report (``qc.schema.json``) for a capture. Loads the face model on first use."""
    return analyze_capture(capture, detector=detector, settings=settings).report
