"""The models ``warmup`` loads once into a module-level cache, and ``get_models`` for the pipeline.

Importing this module loads no heavy library: torch, MediaPipe and OpenCV come in with ``load_models``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Models:
    mesh: Any  # export.UVMesh: the template cut along its UV seams
    mean_head_mm: np.ndarray  # (5023, 3) FLAME mean head in the contract head frame, mm
    detector: Any  # landmarks.LandmarkDetector
    flame: Any = None  # flame.Flame
    masks: dict = field(default_factory=dict)  # FLAME vertex masks by region name


_MODELS: Models | None = None
_LOCK = threading.Lock()


def load_models() -> Models:
    import torch

    from noseme_ml.doctor import assets_dir
    from noseme_ml.embedding import Embedding
    from noseme_ml.export import load_uv_mesh
    from noseme_ml.fit.frame import DEFAULT_ANCHORS, head_frame
    from noseme_ml.flame import load_default
    from noseme_ml.landmarks import get_detector

    flame, masks = load_default("cuda" if torch.cuda.is_available() else "cpu")
    vertices = flame()[0].double().cpu().numpy()
    embedding = Embedding.load(assets_dir() / "flame" / "mediapipe_dense_embedding.npz")
    on_head = embedding.points(vertices, flame.faces.cpu().numpy())
    points = dict(zip(embedding.landmark_indices.tolist(), on_head, strict=True))
    rot, origin = head_frame(vertices, points[DEFAULT_ANCHORS.lid_left], points[DEFAULT_ANCHORS.lid_right])
    # #7: Fitter.load().warmup() goes here, and Fitter.mean_head() replaces the lines above.
    return Models(load_uv_mesh(), (vertices - origin) @ rot.T, get_detector(), flame, masks)


def get_models() -> Models:
    """The cached models; the first call loads them."""
    global _MODELS
    with _LOCK:
        if _MODELS is None:
            _MODELS = load_models()
        return _MODELS


def warmup() -> None:
    """Load FLAME, its masks, the template UVs and the landmark detector. A second call costs nothing."""
    get_models()
