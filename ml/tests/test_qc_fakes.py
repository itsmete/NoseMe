"""Invented faces for the QC tests: an elliptical landmark cloud, a pose matrix, a detector stand-in.
No test image holds a real or rendered face. (This file has no tests.)"""

import numpy as np

from noseme_ml.landmarks import N_LANDMARKS, FaceDetection


def pose_matrix(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """MediaPipe-style transform (camera space: x right, y up, z to the viewer), written out by hand.

    yaw_deg follows views.json: negative turns the nose to the right of the photo."""
    y, p, r = np.radians([-yaw_deg, -pitch_deg, roll_deg])  # right-hand angles about y, x, z
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ rx @ ry
    return matrix


def ellipse_landmarks(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    """478 points inside an ellipse; the face outline indices lie on it, the cheeks at its sides."""
    from noseme_ml.qc.metrics import FACE_OVAL  # lazy: the metrics module is not needed by every test

    points = np.zeros((N_LANDMARKS, 3), np.float32)
    points[:, 0], points[:, 1] = cx, cy
    for k, index in enumerate(FACE_OVAL):
        angle = 2 * np.pi * k / len(FACE_OVAL)
        points[index, :2] = (cx + rx * np.cos(angle), cy + ry * np.sin(angle))
    for index, side in ((205, -1), (50, -1), (425, 1), (280, 1)):  # person's right cheeks, then left
        points[index, :2] = (cx + side * 0.5 * rx, cy + 0.2 * ry)
    return points


def face(width, height, yaw=0.0, size=0.45, blendshapes=None, num_faces=1) -> FaceDetection:
    """A detection whose face box is ``size`` of the image height, centered."""
    ry = size * height / 2
    return FaceDetection(
        num_faces=num_faces,
        landmarks=ellipse_landmarks(width / 2, height / 2, 0.7 * ry, ry),
        transform=pose_matrix(yaw),
        blendshapes=blendshapes or {"jawOpen": 0.02, "mouthSmileLeft": 0.05, "mouthSmileRight": 0.05},
    )


class FakeDetector:
    """Looks the detection up by image width, so each test photo gets its own face."""

    def __init__(self, by_width: dict[int, FaceDetection]):
        self.by_width = by_width

    def detect(self, rgb, max_side=None) -> FaceDetection:
        return self.by_width.get(rgb.shape[1], FaceDetection(num_faces=0))


def textured(width: int, height: int, mean: float = 128, contrast: float = 60, seed: int = 0) -> np.ndarray:
    """Gray noise image: sharp (high Laplacian variance) at ``contrast`` > 0, flat at 0."""
    noise = np.random.default_rng(seed).normal(mean, contrast, (height, width, 1))
    return np.clip(np.repeat(noise, 3, axis=2), 0, 255).astype(np.uint8)
