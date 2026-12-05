"""One object that holds everything the fit needs, loaded once: FLAME, the dense embedding, masks, anchors."""

from __future__ import annotations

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

    @classmethod
    def load(
        cls,
        device: str | None = None,
        assets: str | Path | None = None,
        learned: bool | None = None,
        bias: bool | str | None = None,
    ) -> Fitter:
        """``learned`` (default: env ``NOSEME_FIT_LEARNED=1``) swaps in the settings learned by #74.

        ``bias`` (default: env ``NOSEME_FIT_BIAS``, on unless it is ``0``) uses the calibration measured on
        rendered heads (``noseme_ml.learn.bias``), ``assets/learned/landmark_bias.npz``, if that file exists.
        ``"offsets"`` uses its landmark offsets but not its shape map.
        """
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if bias is None:
            bias = {"0": False, "offsets": "offsets"}.get(os.environ.get("NOSEME_FIT_BIAS", ""), True)
        fitter = _load(device, str(assets) if assets else None, bias)
        if learned or (learned is None and os.environ.get("NOSEME_FIT_LEARNED") == "1"):
            from noseme_ml.learn import learned_settings

            config, weights = learned_settings(fitter.landmark_ids)
            return replace(fitter, config=config, landmark_weights=weights)
        return fitter

    def fit(self, views: list[ViewObservation], config: FitConfig | None = None) -> FitResult:
        """Fit the views. Raises ``FitError`` for a view that is no face. Any error frees the GPU cache."""
        try:
            raw = fit_views(
                views, self.model, self.landmark_ids, config or self.config, self.landmark_weights
            )
            return finish(raw, views, self.model, self.landmark_ids, self.eyeballs, self.anchors)
        except BaseException:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    @classmethod
    def unload(cls) -> None:
        """Drop the loaded models and give the GPU memory back."""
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
        points = self.model.surface_points(zero_s, zero_e).cpu().numpy()
        row = {int(m): i for i, m in enumerate(self.landmark_ids)}
        rot, origin = head_frame(
            verts, points[row[self.anchors.lid_left]], points[row[self.anchors.lid_right]], self.anchors
        )
        return (verts - origin) @ rot.T

    def warmup(self) -> None:
        """Fit one synthetic head so the first real request does not pay for CUDA start-up (about 2 s)."""
        scene = render_scene(self.model, self.eyeballs, np.random.default_rng(0), n_shape=50)
        self.fit(scene.views)


@lru_cache(maxsize=4)
def _load(device: str, assets: str | None, bias: bool | str = True) -> Fitter:
    from noseme_ml.learn.bias import load_bias

    folder = (Path(assets) if assets else assets_dir()) / "flame"
    flame = Flame(load_flame(folder / "flame2023_Open.pkl")).to(device)
    embedding = Embedding.load(folder / "mediapipe_dense_embedding.npz")
    layer = EmbeddingLayer(embedding, flame.faces.cpu().numpy()).to(device)
    masks = load_masks(folder / "FLAME_masks.pkl")
    eyeballs = {"left": masks["left_eyeball"], "right": masks["right_eyeball"]}
    offset, shape_map = load_bias(embedding.landmark_indices, folder.parent) if bias else (None, None)
    model = LandmarkFlame(flame, layer, offset=offset, shape_map=None if bias == "offsets" else shape_map)
    return Fitter(model, embedding.landmark_indices, eyeballs)
