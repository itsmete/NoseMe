"""MICA (Zielon/MICA): the identity shape from one photo, through ArcFace features, in metric scale.

Only two parts of MICA run: its ArcFace backbone and its mapping network (ArcFace features to a FLAME 2020
shape code). MICA's own FLAME layer, insightface and chumpy are not needed: the shape code goes through our
FLAME 2020 reader (neutral, zero pose, so the vertices are template + shapedirs @ code).

The crop is insightface's ``norm_crop`` (112 px, the ArcFace 5-point template), the five points taken
from MediaPipe instead of insightface's detector: the iris centres, the nose tip and the mouth corners.

``assets/mica/`` holds ``repo/`` (the git clone) and ``weights/mica.tar``.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from common import flame2020_vertices_mm, umeyama

from noseme_ml.doctor import assets_dir

ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]
)  # insightface's 112 px template: eye, eye, nose tip, mouth corner, mouth corner (image left first)
MP_IRIS, MP_NOSE_TIP, MP_MOUTH = (468, 473), 1, (61, 291)


def _module(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def five_points(landmarks_px: np.ndarray) -> np.ndarray:
    """The 5 ArcFace points from 478 MediaPipe landmarks, in the template's order."""
    eyes = sorted((landmarks_px[i, :2] for i in MP_IRIS), key=lambda p: p[0])
    mouth = sorted((landmarks_px[i, :2] for i in MP_MOUTH), key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], landmarks_px[MP_NOSE_TIP, :2], mouth[0], mouth[1]], dtype=float)


def arcface_crop(rgb: np.ndarray, landmarks_px: np.ndarray, size: int = 112) -> np.ndarray:
    """insightface ``norm_crop``: a similarity that puts the 5 points on the template."""
    s, rot, t = umeyama(five_points(landmarks_px), ARCFACE_DST * size / 112.0)
    matrix = np.hstack([s * rot, t[:, None]])
    return cv2.warpAffine(rgb, matrix, (size, size), borderValue=0.0)


class Mica:
    def __init__(self, device: str):
        root = assets_dir() / "mica"
        stubs = {  # what MICA's two files import but this trial never runs
            "loguru": types.SimpleNamespace(logger=types.SimpleNamespace(info=print)),
            "models": types.SimpleNamespace(),
            "models.flame": types.SimpleNamespace(FLAME=None),
        }
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            arcface = _module("mica_arcface", root / "repo" / "models" / "arcface.py")
            generator = _module("mica_generator", root / "repo" / "models" / "generator.py")
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        numpy_globals = [  # the checkpoint holds a few numpy arrays next to the tensors: allow only those
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            (np.ndarray, "numpy.ndarray"),
            (np.dtype, "numpy.dtype"),
            *[(type(np.dtype(c)), f"numpy.dtypes.{type(np.dtype(c)).__name__}") for c in "fdilbBq?"],
        ]
        with torch.serialization.safe_globals(numpy_globals):
            checkpoint = torch.load(root / "weights" / "mica.tar", map_location="cpu", weights_only=True)
        self.arcface = arcface.Arcface()
        self.arcface.load_state_dict(checkpoint["arcface"])
        self.mapping = generator.MappingNetwork(512, 300, 300, 3)  # MICA's config: n_shape 300, 3 layers
        prefix = "regressor."
        self.mapping.load_state_dict(
            {k[len(prefix) :]: v for k, v in checkpoint["flameModel"].items() if k.startswith(prefix)}
        )
        self.arcface, self.mapping = self.arcface.to(device).eval(), self.mapping.to(device).eval()
        self.device = device

    @torch.no_grad()
    def shape_code(self, rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
        """The FLAME 2020 shape code (300,) of the face in ``rgb`` (H, W, 3 uint8 RGB)."""
        crop = arcface_crop(rgb, landmarks_px).astype(np.float32)
        blob = torch.as_tensor((crop - 127.5) / 127.5).permute(2, 0, 1)[None].to(self.device)
        features = F.normalize(self.arcface(blob))
        return self.mapping(features)[0].double().cpu().numpy()

    def head(self, rgb: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The code and its neutral FLAME 2020 head, (5023, 3) mm, MICA's own (metric) size."""
        code = self.shape_code(rgb, landmarks_px)
        return code, flame2020_vertices_mm(code)
