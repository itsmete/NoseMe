"""Video frames as views: every useful frame of the capture's video, each with its own measured angle.

The video is read once. A frame every ``1 / video_fps`` seconds is measured like an extra photo
(``qc.rules.input_reason``: one face, sharp, lit, in the picture, eyes open). Of the frames that show the
same view (heads turned less than ``video_step_deg`` apart) only the sharpest stays, and a frame that shows
the view of a photo is dropped, since the photo is the better picture. The rest are candidates: the job
picks the views it uses among them and the extra photos (``pipeline/pick.py``). More than
``video_max_views`` of them are thinned evenly from one side to the other, so their pictures fit in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from noseme_ml.landmarks import FaceDetection
from noseme_ml.landmarks.pose import turn_between
from noseme_ml.qc.metrics import Metrics, measure
from noseme_ml.qc.rules import input_reason
from noseme_ml.qc.settings import SETTINGS, QCSettings


@dataclass
class Frame:
    index: int  # the frame's number in the video, from 0
    time_s: float
    size: tuple[int, int]  # width, height
    detection: FaceDetection
    metrics: Metrics | None
    reason: str | None  # why it is not used (a ``report.json`` reason code); None: it is a view
    rgb: np.ndarray | None = None  # the picture, kept only for a frame that is a view


def pick_frames(path: Path, detector, shown: list[np.ndarray], settings: QCSettings = SETTINGS):
    """Every frame looked at, in order. A generator: it yields its progress (0 to 1) and returns the list.

    ``shown`` are the head transforms of the photos already in use. A video that cannot be read gives an
    empty list.
    """
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    total = max(1.0, video.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, round(fps / settings.video_fps))
    frames: list[Frame] = []
    kept: list[Frame] = []
    index = -1
    try:
        while video.grab():
            index += 1
            if index % every:
                continue
            ok, bgr = video.retrieve()
            if not ok:
                continue
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            size = (rgb.shape[1], rgb.shape[0])
            detection = detector.detect(rgb, max_side=settings.max_side)
            metrics = measure(rgb, detection, settings) if detection.found else None
            frame = Frame(index, index / fps, size, detection, metrics, None)
            frame.reason = input_reason(size, detection, metrics, settings)
            frames.append(frame)
            if frame.reason is None:
                _keep_sharpest(frame, rgb, kept, shown, settings.video_step_deg)
            yield min(index / total, 0.99)
    finally:
        video.release()
    if len(kept) > settings.video_max_views:  # keep an even spread from one side of the head to the other
        kept.sort(key=lambda frame: frame.metrics.yaw_deg)
        stay = set(np.linspace(0, len(kept) - 1, settings.video_max_views).round().astype(int).tolist())
        for place, frame in enumerate(kept):
            if place not in stay:
                frame.reason, frame.rgb = "duplicate", None
    return frames


def _keep_sharpest(frame: Frame, rgb: np.ndarray, kept: list[Frame], shown: list, step_deg: float) -> None:
    def near(transform: np.ndarray) -> bool:
        return turn_between(frame.detection.transform, transform) < step_deg

    rivals = [other for other in kept if near(other.detection.transform)]
    sharper = any(other.metrics.blur_score >= frame.metrics.blur_score for other in rivals)
    if sharper or any(near(transform) for transform in shown):
        frame.reason = "duplicate"
        return
    for other in rivals:  # this frame shows their view better
        other.reason, other.rgb = "duplicate", None
        kept.remove(other)
    frame.rgb = rgb
    kept.append(frame)
