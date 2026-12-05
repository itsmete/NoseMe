"""Run a fitter on synthetic scenes of real FLAME heads, then score it: the numbers of ``docs/EVAL.md``.

``evaluate`` is the one call: a fit function and scenes in, errors in mm and fit times out. The CLI and the
learned fit weights of #74 (as their outer loss) both call it. Imports torch, so import it by its own name.

Every head, fitted or true, is compared in the contract head frame (``docs/ML_INTERFACE.md`` section 1), which
is what the product delivers. The truth is moved into that frame by the same anchors the fit uses.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from noseme_ml.eval.metrics import Align, NoseLandmarks, Stat, nose_errors, vertex_error
from noseme_ml.fit.frame import DEFAULT_ANCHORS, Anchors, head_frame
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.observation import FitError, ViewObservation
from noseme_ml.fit.synthetic import Scene, render_scene

# Where each camera stands, in degrees around the head: positive is the person's left (fit/camera.py).
VIEW_AZIMUTH = {"front": 0.0, "right45": -45.0, "left45": 45.0, "right90": -90.0, "left90": 90.0}
BASE_VIEWS, PROFILE_VIEWS = ("front", "right45", "left45"), ("right90", "left90")
DISTANCE_MM, FOCAL_35MM = 400.0, 26.0  # the capture of #68
ALIGNMENTS: tuple[Align, ...] = ("rigid", "none")


@dataclass(frozen=True)
class Head:
    vertices: np.ndarray  # (V, 3) mm in the head frame, the fitted scale applied
    scale: float = 1.0  # the size factor inside ``vertices`` (the iris reading); a scene head is true at 1.0


FitFn = Callable[[list[ViewObservation]], np.ndarray | Head]  # photos in, the head in the head frame out


@dataclass(frozen=True)
class World:
    model: LandmarkFlame
    eyeballs: dict[str, np.ndarray]  # vertex numbers of "left" (+X) and "right" eyeball, for the iris rings
    regions: dict[str, np.ndarray]  # vertex numbers of "face" (the alignment) and "nose"
    nose: NoseLandmarks
    to_frame: Callable[[np.ndarray], np.ndarray]  # a head in the FLAME frame to the contract head frame

    @property
    def mean_head(self) -> np.ndarray:
        """The FLAME mean head (shape 0, neutral) in the head frame."""
        return self.to_frame(self.model.flame()[0].double().cpu().numpy())


def frame_mapper(model: LandmarkFlame, anchors: Anchors = DEFAULT_ANCHORS) -> Callable:
    """``to_frame`` from the frame anchors, as in ``pipeline.models.load_models``."""
    rows = {int(i): r for r, i in enumerate(model.layer.landmark_indices.tolist())}
    corners, bary = model.layer.corners.cpu().numpy(), model.layer.bary.cpu().numpy()

    def to_frame(vertices: np.ndarray) -> np.ndarray:
        points = (vertices[corners] * bary[:, :, None]).sum(1)  # the embedded MediaPipe points
        rot, origin = head_frame(
            vertices, points[rows[anchors.lid_left]], points[rows[anchors.lid_right]], anchors
        )
        return (vertices - origin) @ rot.T

    return to_frame


def load_world(device: str = "cpu", assets: str | None = None, bias: bool = True) -> World:
    """Real FLAME 2023, its masks and the dense MediaPipe embedding from ``assets/`` (not in Git).

    ``bias`` adds the landmark offsets of ``noseme_ml.learn.bias`` when their file exists, as the Fitter does:
    the scenes' landmarks are then where MediaPipe would read them.
    """
    from noseme_ml.doctor import assets_dir
    from noseme_ml.embedding import Embedding, EmbeddingLayer
    from noseme_ml.flame import load_default
    from noseme_ml.learn.bias import load_bias

    flame, masks = load_default(device, assets)
    folder = Path(assets) if assets else assets_dir()
    embedding = Embedding.load(folder / "flame" / "mediapipe_dense_embedding.npz")
    layer = EmbeddingLayer(embedding, flame.faces.cpu().numpy()).to(device)
    offset, shape_map = load_bias(embedding.landmark_indices, folder) if bias else (None, None)
    model = LandmarkFlame(flame, layer, offset=offset, shape_map=shape_map)

    def region(name: str) -> np.ndarray:
        return np.flatnonzero(masks[name].cpu().numpy())

    return World(
        model,
        {"left": region("left_eyeball"), "right": region("right_eyeball")},
        {"face": region("face"), "nose": region("nose")},
        NoseLandmarks.from_table(),
        frame_mapper(model),
    )


def make_scenes(world: World, n: int = 50, seed: int = 0, views: tuple[str, ...] = BASE_VIEWS) -> list[Scene]:
    """``n`` random identities photographed from ``views``. Head ``i`` depends on ``(seed, i)`` only."""
    camera = {
        "azimuths": tuple(VIEW_AZIMUTH[v] for v in views),
        "distance": DISTANCE_MM,
        "focal_35mm": FOCAL_35MM,
    }
    return [
        render_scene(world.model, world.eyeballs, np.random.default_rng([seed, i]), **camera)
        for i in range(n)
    ]


@dataclass(frozen=True)
class EvalResult:
    n_heads: int  # scenes the fitter handled
    n_failed: int  # scenes it raised ``FitError`` on: left out of the errors
    errors: dict[str, dict[str, Stat]]  # alignment -> measure -> error in mm (see ``score``), as delivered
    errors_true_scale: dict[str, dict[str, Stat]]  # the same with each head's own scale taken out
    scale: Stat  # the size factors the fitter applied (1.0 for a fitter without one)
    seconds: Stat  # fit time per head


def score(pred: np.ndarray, truth: np.ndarray, world: World) -> dict[str, dict[str, Stat]]:
    """Errors (mm) of heads ``(N, V, 3)``, for ``rigid`` (fitted on the face region) and ``none``.

    ``face`` and ``nose`` are vertex errors over those regions; ``pronasale``, ``tip_projection`` and
    ``alar_base_width`` are the nose measurements of ``eval.metrics``.
    """
    face, nose = world.regions["face"], world.regions["nose"]
    return {
        align: {
            "face": vertex_error(pred, truth, face, align, face),
            "nose": vertex_error(pred, truth, nose, align, face),
            **nose_errors(pred, truth, world.nose, align, face),
        }
        for align in ALIGNMENTS
    }


def evaluate(fit: FitFn, scenes: list[Scene], world: World, *, warmup: bool = True) -> EvalResult:
    """Run ``fit`` on each scene's photos, time it, and score the heads against the true ones."""
    if warmup:  # CUDA start-up and caches are not the cost of a head
        with contextlib.suppress(FitError):
            fit(scenes[0].views)
    heads, truths, seconds = [], [], []
    for scene in scenes:
        start = time.perf_counter()
        try:
            head = fit(scene.views)
        except FitError:
            continue
        seconds.append(time.perf_counter() - start)
        heads.append(head if isinstance(head, Head) else Head(head))
        truths.append(world.to_frame(scene.vertices))
    if not heads:
        raise RuntimeError(f"the fitter failed on all {len(scenes)} scenes")
    truth = np.stack(truths)
    delivered = score(np.stack([h.vertices for h in heads]), truth, world)
    true_size = score(np.stack([h.vertices / h.scale for h in heads]), truth, world)
    scales = Stat.of([h.scale for h in heads])
    return EvalResult(len(heads), len(scenes) - len(heads), delivered, true_size, scales, Stat.of(seconds))
