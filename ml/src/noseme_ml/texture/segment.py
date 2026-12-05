"""What each pixel of a photo shows: MediaPipe's multiclass selfie segmenter (Apache-2.0).

The texture uses it to keep background and clothes off the head, and to know where the hair is. The model
works at 256 x 256; the class map comes back at the photo's own size.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from noseme_ml.doctor import assets_dir

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)  # the model's categories, in its order
MODEL_SIDE = 512  # the photo is shrunk to this long side first: the model sees 256 px anyway


def default_model_path() -> Path:
    return assets_dir() / "mediapipe" / "selfie_multiclass_256x256.tflite"


class Segmenter:
    """Loads the model once. Calls are serialized: MediaPipe tasks are not thread safe."""

    def __init__(self, model_path: str | Path | None = None):
        path = Path(model_path) if model_path is not None else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"segmenter model not found: {path} (run scripts/fetch_assets.sh)")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp, self._lock = mp, threading.Lock()
        self._task = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE,
                output_category_mask=True,
                output_confidence_masks=False,
            )
        )

    def classes(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W) uint8 category of every pixel of an (H, W, 3) uint8 RGB photo."""
        height, width = rgb.shape[:2]
        scale = min(1.0, MODEL_SIDE / max(height, width))
        small = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        with self._lock:
            mask = self._task.segment(image).category_mask.numpy_view().copy()
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
