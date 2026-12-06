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
    texels: Any = None  # texture.TexelMap of the UV layout; None gives the flat texture
    segmenter: Any = None  # texture.segment.Segmenter: background, clothes and hair in the photos


_MODELS: Models | None = None
_LOCK = threading.Lock()


def load_models() -> Models:
    import torch

    from noseme_ml.export import load_uv_mesh
    from noseme_ml.fit import Fitter
    from noseme_ml.flame import load_default
    from noseme_ml.landmarks import get_detector
    from noseme_ml.pipeline.fit import warm_smirk
    from noseme_ml.texture import bake, build_texel_map
    from noseme_ml.texture.segment import Segmenter

    flame, masks = load_default("cuda" if torch.cuda.is_available() else "cpu")
    fitter = Fitter.load()
    fitter.warmup()  # the first fit pays for CUDA start-up (about 2 s): let it be this one
    warm_smirk()  # only when the shape is smirk or vggt (doctor.shape_mode): their models and the fitter
    mesh = load_uv_mesh()
    texels = build_texel_map(mesh)
    # The texel map onto the GPU and the bake's kernels loaded, the eyes' and ears' too.
    as_numpy = {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in masks.items()}
    bake.warm_up(texels, mesh, fitter.mean_head(), as_numpy)
    return Models(mesh, fitter.mean_head(), get_detector(), flame, masks, texels, Segmenter())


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
