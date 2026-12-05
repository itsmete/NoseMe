"""Numbers measured on one photo: pose, size, sharpness, exposure, side light and expression.

Everything except the pose is computed on a face crop that is resized to a fixed height, so the values do
not depend on the camera resolution. All functions are pure; thresholds live in ``settings.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from noseme_ml.landmarks import FaceDetection
from noseme_ml.landmarks.pose import head_angles
from noseme_ml.qc.settings import SETTINGS, QCSettings

# MediaPipe face mesh indices: the face outline, and the cheek pairs (person's right, person's left).
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)  # fmt: skip
CHEEK_PAIRS = ((205, 425), (50, 280))
CHEEK_RADIUS = 0.05  # of the crop height
CLIPPED_LUMA = 250 / 255
MARGIN = 0.05  # crop margin around the landmark box, of the box size


@dataclass(frozen=True)
class Metrics:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    face_fraction: float  # landmark box height over image height
    face_px: float  # landmark box height in pixels
    blur_score: float  # variance of the Laplacian, 8-bit gray, on the crop at ``crop_height``
    brightness: float  # mean luma on the face, 0..1
    p90_brightness: float
    clipped_fraction: float
    light_imbalance: float  # |left - right| over the mean of both cheeks
    neutral_score: float  # 1 = neutral


def neutral_score(blendshapes: dict[str, float]) -> float:
    """1 minus the strongest of smile, jaw open and mouth pucker."""
    smile = (blendshapes.get("mouthSmileLeft", 0.0) + blendshapes.get("mouthSmileRight", 0.0)) / 2
    strongest = max(smile, blendshapes.get("jawOpen", 0.0), blendshapes.get("mouthPucker", 0.0))
    return float(1.0 - min(max(strongest, 0.0), 1.0))


def face_crop(rgb: np.ndarray, landmarks: np.ndarray, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The face box (with a margin) resized to ``height`` pixels high, and the landmarks in its pixels."""
    h, w = rgb.shape[:2]
    x0, y0 = landmarks[:, :2].min(axis=0)
    x1, y1 = landmarks[:, :2].max(axis=0)
    mx, my = MARGIN * (x1 - x0), MARGIN * (y1 - y0)
    x0, y0 = int(max(0, np.floor(x0 - mx))), int(max(0, np.floor(y0 - my)))
    x1, y1 = int(min(w, np.ceil(x1 + mx))), int(min(h, np.ceil(y1 + my)))
    crop = rgb[y0:y1, x0:x1]
    scale = height / crop.shape[0]
    size = (max(1, round(crop.shape[1] * scale)), height)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    crop = cv2.resize(crop, size, interpolation=interpolation)
    points = (landmarks[:, :2] - [x0, y0]) * scale
    return crop, points


def _luma(crop: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)


def _oval_mask(points: np.ndarray, shape: tuple[int, int], erode: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(points[list(FACE_OVAL)]).astype(np.int32)], 1)
    if erode > 0:
        mask = cv2.erode(mask, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    return mask.astype(bool)


def _disc_mean(luma: np.ndarray, center: np.ndarray, radius: float) -> float:
    mask = np.zeros(luma.shape, np.uint8)
    cv2.circle(mask, (round(float(center[0])), round(float(center[1]))), max(1, round(radius)), 1, -1)
    inside = luma[mask.astype(bool)]
    return float(inside.mean()) if inside.size else float(luma.mean())


def measure(rgb: np.ndarray, detection: FaceDetection, settings: QCSettings = SETTINGS) -> Metrics:
    """All metrics of one photo with a face. ``rgb`` is the full photo, landmarks are in its pixels."""
    landmarks, height = detection.landmarks, rgb.shape[0]
    yaw, pitch, roll = head_angles(detection.transform)
    box_h = float(np.ptp(landmarks[:, 1]))

    crop, points = face_crop(rgb, landmarks, settings.crop_height)
    gray = _luma(crop)
    inner = _oval_mask(points, gray.shape, erode=max(2, settings.crop_height // 40))
    if inner.sum() < 50:  # degenerate landmarks: fall back to the whole crop
        inner = np.ones(gray.shape, bool)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)  # keeps sensor noise out of the sharpness number
    blur = float(cv2.Laplacian(smooth, cv2.CV_64F)[inner].var())

    face_luma = gray[inner] / 255.0
    cheeks = [
        (
            _disc_mean(gray, points[a], CHEEK_RADIUS * gray.shape[0]),
            _disc_mean(gray, points[b], CHEEK_RADIUS * gray.shape[0]),
        )
        for a, b in CHEEK_PAIRS
    ]
    right, left = np.mean([c[0] for c in cheeks]), np.mean([c[1] for c in cheeks])
    imbalance = float(abs(left - right) / max((left + right) / 2, 1.0))

    return Metrics(
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        face_fraction=box_h / height,
        face_px=box_h,
        blur_score=blur,
        brightness=float(face_luma.mean()),
        p90_brightness=float(np.percentile(face_luma, 90)),
        clipped_fraction=float((face_luma >= CLIPPED_LUMA).mean()),
        light_imbalance=imbalance,
        neutral_score=neutral_score(detection.blendshapes or {}),
    )
