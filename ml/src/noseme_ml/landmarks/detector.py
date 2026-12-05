"""MediaPipe Face Landmarker: 478 landmarks, 52 blendshapes and the head transform of the largest face.

The model file is ``assets/mediapipe/face_landmarker.task`` (set ``NOSEME_ASSETS`` to use another assets
folder). It is loaded once per ``LandmarkDetector``. The detector runs in IMAGE mode, on the CPU.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from noseme_ml.doctor import assets_dir

N_LANDMARKS = 478
N_BLENDSHAPES = 52
MAX_FACES = 4  # enough to tell "more than one face"; the largest one is returned


def default_model_path() -> Path:
    return assets_dir() / "mediapipe" / "face_landmarker.task"


@dataclass(frozen=True)
class FaceDetection:
    """What MediaPipe found in one image. ``num_faces`` counts every face; the arrays are the largest one's.

    ``landmarks`` is (478, 3) float32: x and y in pixels of the image that was passed in, z is
    MediaPipe's relative depth (about the scale of x in normalized image units, smaller = closer to
    the camera; not pixels). ``transform`` is MediaPipe's 4x4 facial transformation matrix (canonical face
    to camera space, x right, y up, z toward the viewer, translation in cm). ``blendshapes`` maps
    the 52 ARKit-style names (and ``_neutral``) to scores in 0..1.
    """

    num_faces: int
    landmarks: np.ndarray | None = None
    transform: np.ndarray | None = None
    blendshapes: dict[str, float] | None = None

    @property
    def found(self) -> bool:
        return self.num_faces > 0


class LandmarkDetector:
    """Loads ``face_landmarker.task`` once. Calls are serialized: MediaPipe tasks are not thread safe."""

    def __init__(self, model_path: str | Path | None = None, *, landmarker: Any = None):
        """``landmarker`` replaces the MediaPipe task (for tests); it needs ``detect(mp_image)``."""
        self._lock = threading.Lock()
        self._mp: Any = None
        if landmarker is not None:
            self._landmarker = landmarker
            return
        path = Path(model_path) if model_path is not None else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"face landmarker model not found: {path} (run scripts/fetch_assets.sh)")
        import mediapipe as mp  # heavy: imported only when a model is really loaded
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=MAX_FACES,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def detect(self, rgb: np.ndarray, max_side: int | None = None) -> FaceDetection:
        """Find faces in an (H, W, 3) uint8 RGB image.

        With ``max_side`` the image is shrunk before MediaPipe sees it when its long side is larger; the
        landmarks always come back in pixels of the image passed in.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be an (H, W, 3) uint8 array")
        height, width = rgb.shape[:2]
        small = rgb
        if max_side is not None and max(height, width) > max_side:
            scale = max_side / max(height, width)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        result = self._run(np.ascontiguousarray(small))
        faces = result.face_landmarks
        if not faces:
            return FaceDetection(num_faces=0)

        points = [np.array([[p.x, p.y, p.z] for p in face], dtype=np.float32) for face in faces]
        # The largest face is the one with the largest landmark bounding box.
        sizes = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in points]
        best = int(np.argmax(sizes))
        landmarks = points[best].copy()
        landmarks[:, 0] *= width  # normalized coordinates do not depend on the shrink
        landmarks[:, 1] *= height

        transforms = getattr(result, "facial_transformation_matrixes", None) or []
        transform = (
            np.asarray(transforms[best], dtype=np.float64).reshape(4, 4) if best < len(transforms) else None
        )
        shapes = getattr(result, "face_blendshapes", None) or []
        blendshapes = {c.category_name: float(c.score) for c in shapes[best]} if best < len(shapes) else None
        return FaceDetection(
            num_faces=len(faces), landmarks=landmarks, transform=transform, blendshapes=blendshapes
        )

    def _run(self, rgb: np.ndarray) -> Any:
        with self._lock:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb) if self._mp else rgb
            return self._landmarker.detect(mp_image)


@lru_cache(maxsize=1)
def get_detector() -> LandmarkDetector:
    """The shared detector of this process, built on first use."""
    return LandmarkDetector()
