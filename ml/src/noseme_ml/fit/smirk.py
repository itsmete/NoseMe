"""The face shape from SMIRK: one look at the front photo gives 300 FLAME 2020 shape coefficients.

It is used (DECISIONS row 32) when its files below are here, unless ``NOSEME_SHAPE=fit``;
``NOSEME_SHAPE=smirk`` asks for it alone, ``vggt`` (the default when VGGT's files are here too) refines its
head (``fit.vggt``).
Without it the shape is the landmark fit's own, and so it is whenever SMIRK fails to load: that is said once,
in the log, and never an error.

It needs, all outside Git (docs/LICENSES.md; the weights and FLAME 2020 are for non-commercial use only):

* ``assets/smirk/weights/SMIRK_em1.pt``, the checkpoint of georgeretsi/smirk. Only its shape encoder is read.
* ``assets/flame/FLAME2020/generic_model.pkl``, the head model those coefficients belong to.
* ``timm`` 0.9.16, the library of the backbone. It is not in ``uv.lock`` (it would bring a third torch build
  into it): when it is not installed, it is read from ``assets/smirk/pylib`` if that folder exists
  (``TIMM_HOW`` fills it).

The shape encoder below follows ``src/smirk_encoder.py`` of SMIRK (MIT, Retsinas et al., CVPR 2024): a
MobileNetV3 backbone and one linear layer. The backbone is built without pretrained weights, every number
comes from the checkpoint, and nothing is fetched at run time. The crop is the one of SMIRK's demo: a square
of 1.4 times the MediaPipe landmark box, 224 px, RGB in 0..1.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from noseme_ml.doctor import assets_dir, shape_mode, shape_said

ENV = "NOSEME_SHAPE"
VERSION = "SMIRK em1 on the front photo (FLAME 2020 shape)"  # report.json versions.shape
WEIGHTS = "smirk/weights/SMIRK_em1.pt"
FLAME_2020 = "flame/FLAME2020/generic_model.pkl"
PYLIB = "smirk/pylib"
TIMM_HOW = (
    "uv pip install --no-deps --target <assets>/smirk/pylib timm==0.9.16 huggingface_hub safetensors pyyaml"
)
BACKBONE = "tf_mobilenetv3_large_minimal_100"
N_SHAPE = 300
CROP_SCALE, CROP_SIZE = 1.4, 224
_PREFIX = "smirk_encoder.shape_encoder."  # the shape encoder's keys in the checkpoint

log = logging.getLogger(__name__)


class SmirkUnavailable(RuntimeError):
    """Something SMIRK needs is not on this machine. The message says what and where to get it."""


def wanted() -> bool:
    """The shape is ``smirk`` or ``vggt`` (SMIRK's head refined by VGGT, ``fit.vggt``): asked for by
    ``NOSEME_SHAPE``, or, unset, SMIRK's files are here (``doctor.shape_mode``). ``fit`` keeps the landmark
    fit's shape."""
    return shape_mode() in ("smirk", "vggt")


def crop_face(rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
    """SMIRK's input: the square of 1.4 times the landmark box around its center, (224, 224, 3) uint8."""
    import cv2

    xy = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    (left, top), (right, bottom) = xy.min(0), xy.max(0)
    side = int((right - left + bottom - top) / 2 * CROP_SCALE)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    half, last = side / 2, CROP_SIZE - 1
    src = np.array([[cx - half, cy - half], [cx - half, cy + half], [cx + half, cy - half]], dtype=np.float32)
    dst = np.array([[0, 0], [0, last], [last, 0]], dtype=np.float32)
    matrix = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(rgb, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR)


@dataclass
class SmirkShape:
    """The loaded encoder and the FLAME 2020 shape space. ``encoder`` maps (1, 3, 224, 224) to (1, 300)."""

    encoder: Any
    template_mm: np.ndarray  # (V, 3) FLAME 2020 mean head
    shape_dirs_mm: np.ndarray  # (V * 3, 300)
    device: str = "cpu"

    def shape(self, rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
        """The (300,) FLAME 2020 shape coefficients of the face in the photo."""
        import torch

        crop = np.ascontiguousarray(crop_face(rgb, landmarks_px))
        image = torch.as_tensor(crop).permute(2, 0, 1)[None].float().div(255).to(self.device)
        with torch.no_grad():
            return self.encoder(image)[0].double().cpu().numpy()

    def vertices(self, shape: np.ndarray) -> np.ndarray:
        """The neutral head of those coefficients, (V, 3) mm, in the FLAME frame and vertex order."""
        return self.template_mm + (self.shape_dirs_mm[:, : len(shape)] @ shape).reshape(-1, 3)

    def head(self, rgb: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(shape, neutral vertices in mm)`` of the face in the photo."""
        shape = self.shape(rgb, landmarks_px)
        return shape, self.vertices(shape)


def _timm(root: Path):
    try:
        import timm
    except ImportError:
        pylib = root / PYLIB
        if not pylib.is_dir():
            raise SmirkUnavailable(f"timm is not installed and {pylib} is absent ({TIMM_HOW})") from None
        sys.path.append(str(pylib))  # last, so nothing the environment already has is replaced
        log.warning("SMIRK: timm is not installed, reading it from %s", pylib)
        try:
            import timm
        except ImportError as error:
            raise SmirkUnavailable(f"timm cannot be imported, also not from {pylib}: {error}") from error
    return timm


def _encoder(timm, weights: Path, device: str):
    import torch
    from torch import nn

    class ShapeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = timm.create_model(BACKBONE, pretrained=False, features_only=True)
            self.shape_layers = nn.Sequential(nn.Linear(self.encoder.feature_info[-1]["num_chs"], N_SHAPE))

        def forward(self, image):
            features = self.encoder(image)[-1]
            return self.shape_layers(nn.functional.adaptive_avg_pool2d(features, 1).flatten(1))

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k[len(_PREFIX) :]: v for k, v in checkpoint.items() if k.startswith(_PREFIX)}
    if not state:
        raise SmirkUnavailable(f"{weights} holds no SMIRK shape encoder")
    model = ShapeEncoder()
    model.load_state_dict(state)  # strict: a checkpoint of another network is an error
    return model.eval().to(device)


def load(device: str | None = None, assets: str | Path | None = None) -> SmirkShape:
    """Read the weights and FLAME 2020. Raises ``SmirkUnavailable`` naming the first thing that is absent."""
    root = Path(assets) if assets else assets_dir()
    for rel, where in (
        (WEIGHTS, "the Google Drive link in the SMIRK README"),
        (FLAME_2020, "https://flame.is.tue.mpg.de/, FLAME 2020"),
    ):
        if not (root / rel).is_file():
            raise SmirkUnavailable(f"{root / rel} is absent (by hand: {where})")
    timm = _timm(root)
    import torch

    from noseme_ml.flame import load_flame
    from noseme_ml.flame.model import MM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    flame = load_flame(root / FLAME_2020)
    dirs = np.ascontiguousarray(flame.shapedirs[:, :, :N_SHAPE].reshape(-1, N_SHAPE) * MM)
    smirk = SmirkShape(_encoder(timm, root / WEIGHTS, device), flame.v_template * MM, dirs, device)
    smirk.encoder(torch.zeros(1, 3, CROP_SIZE, CROP_SIZE, device=device))  # the first run sets up cuDNN
    return smirk


_LOADED: dict[str, SmirkShape | None] = {}  # one try per process: the model, or None when it is unavailable
_LOCK = threading.Lock()


def get_smirk() -> SmirkShape | None:
    """The loaded SMIRK, or ``None`` when it is not asked for or cannot be loaded (logged once)."""
    if not wanted():
        return None
    with _LOCK:
        if "smirk" not in _LOADED:
            try:
                _LOADED["smirk"] = load()
            except Exception as error:  # noqa: BLE001 - whatever is wrong, the landmark fit still works
                _LOADED["smirk"] = None
                log.warning(
                    "Face shape %s, but SMIRK is unavailable: %s. Using the landmark fit's shape.",
                    shape_said(),
                    error,
                )
        return _LOADED["smirk"]


def unload() -> None:
    """Forget the loaded model (and that loading failed), so the next call tries again."""
    with _LOCK:
        _LOADED.clear()
