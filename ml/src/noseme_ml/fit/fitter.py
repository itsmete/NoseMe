"""One object that holds everything the fit needs, loaded once: FLAME, the dense embedding, masks, anchors."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding import Embedding, EmbeddingLayer
from noseme_ml.fit.frame import DEFAULT_ANCHORS, Anchors, head_frame
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.multiview import FitConfig, fit_views
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.result import FitResult, finish
from noseme_ml.fit.synthetic import render_scene
from noseme_ml.flame import Flame, load_flame, load_masks

# The stages of the default schedule with no shape component opened: cameras, focal and expression only.
GIVEN_SHAPE_SCHEDULE = ((0, 10), (0, 10), (0, 10))


@dataclass
class Fitter:
    """``Fitter.load().fit(views)``: photos' landmarks in, a head in the contract frame out.

    Loading puts FLAME and the landmark bases on the device once (about a second). Fitting 5 views takes
    about a third of a second on the GPU. One fit at a time per process, like the rest of the pipeline.
    """

    model: LandmarkFlame
    landmark_ids: np.ndarray  # MediaPipe numbers of the model's landmark rows
    eyeballs: dict[str, np.ndarray]  # FLAME eyeball vertex numbers, "left" and "right"
    anchors: Anchors = DEFAULT_ANCHORS
    config: FitConfig = FitConfig()
    landmark_weights: np.ndarray | None = None  # trust per landmark row; None trusts all alike
    rest_mm: np.ndarray | None = None  # only on a ``for_given_shape`` fitter: the template it started with

    @classmethod
    def load(
        cls, device: str | None = None, assets: str | Path | None = None, learned: bool | None = None
    ) -> Fitter:
        """``learned`` (default: env ``NOSEME_FIT_LEARNED=1``) swaps in the settings learned by #74."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        fitter = _load(device, str(assets) if assets else None)
        if learned or (learned is None and os.environ.get("NOSEME_FIT_LEARNED") == "1"):
            from noseme_ml.learn import learned_settings

            config, weights = learned_settings(fitter.landmark_ids)
            return replace(fitter, config=config, landmark_weights=weights)
        return fitter

    def fit(
        self,
        views: list[ViewObservation],
        config: FitConfig | None = None,
        neutral: bool = False,
        size: float = 1.0,
    ) -> FitResult:
        """Fit the views. Raises ``FitError`` for a view that is no face. Any error frees the GPU cache.

        ``neutral`` and ``size`` are those of ``finish``: the head without its expression, a fixed size
        factor.
        """
        try:
            raw = fit_views(
                views, self.model, self.landmark_ids, config or self.config, self.landmark_weights
            )
            parts = (self.model, self.landmark_ids, self.eyeballs, self.anchors)
            return finish(raw, views, *parts, neutral=neutral, size=size)
        except BaseException:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    def place(self, fit: FitResult, views: list[ViewObservation]) -> list:
        """A camera on the fitted head for each view that had no part in the fit (``None``: no pose fits)."""
        from noseme_ml.fit.place import place_views

        layer = self.model.layer
        where = layer.corners.cpu().numpy(), layer.bary.cpu().numpy().astype(np.float64)
        factor, oval = fit.focal_factor, self.config.oval_weight
        return place_views(fit.vertices_mm, factor, views, *where, np.asarray(self.landmark_ids), oval)

    @classmethod
    def load_for_given_shape(cls, device: str | None = None, assets: str | Path | None = None) -> Fitter:
        """The loaded fitter's ``for_given_shape`` twin, built once per device like the fitter itself."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return _load_for_given_shape(device, str(assets) if assets else None)

    def for_given_shape(self) -> Fitter:
        """A fitter for heads whose shape comes from elsewhere (SMIRK): see ``fit_given``.

        It has its own copy of the head model, because every ``fit_given`` writes that head into the template,
        and a config that opens no shape component. The landmark layer and the other settings are shared.
        """
        flame = copy.deepcopy(self.model.flame)
        model = LandmarkFlame(flame, self.model.layer, self.model.dtype)
        config = replace(self.config, shape_schedule=GIVEN_SHAPE_SCHEDULE)
        return replace(self, model=model, config=config, rest_mm=flame.template.cpu().numpy().astype(float))

    def fit_given(
        self, views: list[ViewObservation], vertices_mm: np.ndarray, neutral: bool = False, size: float = 1.0
    ) -> FitResult:
        """Fit the cameras, the focal length and the expression to a neutral head that is given.

        ``vertices_mm`` is (V, 3) in the model's vertex order, anywhere in space: it is moved rigidly onto the
        model's own template first. The result is a ``FitResult`` like any other (iris scale, contract head
        frame); its ``shape`` is all zero, since the identity is in the vertices. Only on a
        ``for_given_shape`` fitter. ``neutral``: the result's vertices leave the fitted expression out.
        ``size``: a fixed factor on the iris scale.
        """
        if self.rest_mm is None:
            raise ValueError("fit_given needs a fitter made by for_given_shape")
        if np.shape(vertices_mm) != self.rest_mm.shape:
            raise ValueError(f"the head must be {self.rest_mm.shape}, got {np.shape(vertices_mm)}")
        flame = self.model.flame
        placed = _moved_onto(np.asarray(vertices_mm, dtype=np.float64), self.rest_mm)
        with torch.no_grad():  # in place: the fit's CUDA graphs read these two buffers at fixed addresses
            flame.template.copy_(torch.as_tensor(placed, dtype=flame.template.dtype))
            self.model.mean.copy_(self.model.layer(flame.template[None])[0].to(self.model.dtype))
        return self.fit(views, neutral=neutral, size=size)

    @classmethod
    def unload(cls) -> None:
        """Drop the loaded models and give the GPU memory back."""
        _load_for_given_shape.cache_clear()
        _load.cache_clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mean_head(self) -> np.ndarray:
        """The FLAME mean head (all coefficients zero) in the contract head frame, mm, ``(5023, 3)``."""
        zero_s = torch.zeros(
            self.model.shape_basis.shape[0], dtype=self.model.dtype, device=self.model.mean.device
        )
        zero_e = torch.zeros(
            self.model.expr_basis.shape[0], dtype=self.model.dtype, device=self.model.mean.device
        )
        verts = self.model.vertices(zero_s, zero_e).cpu().numpy()
        points = self.model.points(zero_s, zero_e).cpu().numpy()
        row = {int(m): i for i, m in enumerate(self.landmark_ids)}
        rot, origin = head_frame(
            verts, points[row[self.anchors.lid_left]], points[row[self.anchors.lid_right]], self.anchors
        )
        return (verts - origin) @ rot.T

    def warmup(self) -> None:
        """Fit one synthetic head so the first real request does not pay for CUDA start-up (about 2 s)."""
        scene = render_scene(self.model, self.eyeballs, np.random.default_rng(0), n_shape=50)
        self.fit(scene.views)


@lru_cache(maxsize=2)
def _load(device: str, assets: str | None) -> Fitter:
    folder = (Path(assets) if assets else assets_dir()) / "flame"
    flame = Flame(load_flame(folder / "flame2023_Open.pkl")).to(device)
    embedding = Embedding.load(folder / "mediapipe_dense_embedding.npz")
    layer = EmbeddingLayer(embedding, flame.faces.cpu().numpy()).to(device)
    masks = load_masks(folder / "FLAME_masks.pkl")
    eyeballs = {"left": masks["left_eyeball"], "right": masks["right_eyeball"]}
    return Fitter(LandmarkFlame(flame, layer), embedding.landmark_indices, eyeballs)


@lru_cache(maxsize=2)
def _load_for_given_shape(device: str, assets: str | None) -> Fitter:
    return Fitter.load(device, assets).for_given_shape()


def _moved_onto(points: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``points`` turned and shifted (not scaled) to lie on ``target`` as well as they can (Kabsch)."""
    a, b = points - points.mean(0), target - target.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    flip = np.sign(np.linalg.det(u @ vt))
    return a @ ((u * [1.0, 1.0, flip]) @ vt) + target.mean(0)
