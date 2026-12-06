"""Shared plumbing of the shape trials (#438): an external neutral head goes into our pipeline.

The pattern of the SMIRK trial: the external head (FLAME topology, 5023 vertices, mm) becomes the template of
our FLAME 2023 ``Flame``, and our ``Fitter`` runs with the shape frozen, so it fits only the cameras, the
focal length and the expression, plus the iris scale as usual. Texture, tools and export are ours, unchanged.

Paths come from ``NOSEME_ASSETS``. Nothing here reads or writes a photo.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding import Embedding, EmbeddingLayer
from noseme_ml.fit import FitConfig, Fitter, LandmarkFlame
from noseme_ml.flame import Flame, load_flame, load_masks

# The stages of the default schedule with no shape component opened: cameras, focal and expression only.
FROZEN = FitConfig(shape_schedule=((0, 10), (0, 10), (0, 10)))
# The same with the expression held at zero: only the cameras, the focal length and the iris scale move.
RIGID = FitConfig(shape_schedule=((0, 10), (0, 10), (0, 10)), expression_prior=1e8)


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """``src`` moved rigidly (no scale) onto ``dst``."""
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return a @ ((u * [1, 1, d]) @ vt) + dst.mean(0)


def umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None, scale: bool = True):
    """``s, R, t`` with ``dst ~ s R src + t`` (weighted least squares), any dimension."""
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    a, b = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd((b * w[:, None]).T @ a)
    d = np.ones(src.shape[1])
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1
    rot = (u * d) @ vt
    s = float((sig * d).sum() / (w @ (a**2).sum(1))) if scale else 1.0
    return s, rot, mu_d - s * rot @ mu_s


@lru_cache(maxsize=1)
def flame2023():
    return load_flame(assets_dir() / "flame" / "flame2023_Open.pkl")


@lru_cache(maxsize=1)
def flame2020():
    return load_flame(assets_dir() / "flame" / "FLAME2020" / "generic_model.pkl")


def flame2020_vertices_mm(beta: np.ndarray) -> np.ndarray:
    """The neutral FLAME 2020 head of a shape code (MICA, SMIRK), (5023, 3) mm."""
    data = flame2020()
    return (data.v_template + data.shapedirs[:, :, : len(beta)] @ beta) * 1000.0


def given_fitter(template_mm: np.ndarray, device: str, config: FitConfig = FROZEN) -> Fitter:
    """Our fitter on a head whose shape is given: its template is ``template_mm``, no shape PC opened."""
    folder = assets_dir() / "flame"
    data = flame2023()
    flame = Flame(data)
    aligned = kabsch(np.asarray(template_mm, dtype=float), data.v_template * 1000.0)
    flame.template.copy_(torch.as_tensor(aligned, dtype=torch.float32))
    flame = flame.to(device)
    embedding = Embedding.load(folder / "mediapipe_dense_embedding.npz")
    layer = EmbeddingLayer(embedding, flame.faces.cpu().numpy()).to(device)
    masks = load_masks(folder / "FLAME_masks.pkl")
    eyeballs = {"left": masks["left_eyeball"], "right": masks["right_eyeball"]}
    return Fitter(LandmarkFlame(flame, layer), embedding.landmark_indices, eyeballs, config=config)


def fit_given(fitter: Fitter, views: list, template_mm: np.ndarray):
    """``fitter`` (from ``given_fitter``) on another given head: the template is swapped in place."""
    model = fitter.model
    placed = kabsch(np.asarray(template_mm, dtype=float), flame2023().v_template * 1000.0)
    with torch.no_grad():
        model.flame.template.copy_(torch.as_tensor(placed, dtype=model.flame.template.dtype))
        model.mean.copy_(model.layer(model.flame.template[None])[0].to(model.dtype))
    return fitter.fit(views)


def without_iris_scale(result):
    """The fit with its iris scale taken out: the given head keeps its own size, the photos still match."""
    s = result.scale
    cameras = [replace(c, translation=c.translation / s) for c in result.cameras]  # same pixels, smaller head
    return replace(result, vertices_mm=result.vertices_mm / s, cameras=cameras, scale=1.0)


def size_ratio(pred: np.ndarray, truth: np.ndarray, idx: np.ndarray) -> float:
    """How much bigger ``pred`` is than ``truth`` over the vertices ``idx`` (RMS about the centroid)."""
    p, t = pred[idx] - pred[idx].mean(0), truth[idx] - truth[idx].mean(0)
    return float(np.sqrt((p**2).sum() / (t**2).sum()))
