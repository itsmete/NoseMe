"""Hair volume: push the scalp out to where the photos still show hair.

FLAME is a bald head. For every scalp vertex near the head's outline in a photo, step outward along its
normal (``step_mm`` at a time) and count how far the photo still shows hair there (segmenter class HAIR).
Only vertices whose normal runs nearly across the view ray count: there a step outward moves across the
outline in the photo. The rest of the scalp gets a smooth value from its neighbors, and the thickness falls
to zero at the scalp's edge (the hairline and the neck), so the face is never moved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse

from noseme_ml.texture.segment import HAIR


@dataclass(frozen=True)
class HairSettings:
    step_mm: float = 2.0
    max_mm: float = 36.0  # thicker than this is a hat or a bad mask
    across_view: float = 0.35  # |cos| between normal and view ray below which a vertex is on the outline
    smooth_steps: int = 300  # neighbor averaging rounds that spread and smooth the measured thickness


def hair_thickness(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    scalp: np.ndarray,
    views: list[tuple[np.ndarray, object]],
    settings: HairSettings | None = None,
) -> np.ndarray:
    """(V,) hair thickness in mm per FLAME vertex, 0 off the scalp. ``views`` are (classes, ViewCamera)."""
    cfg = settings or HairSettings()
    normals = trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals
    ids = np.flatnonzero(scalp)
    steps = np.arange(0.0, cfg.max_mm + cfg.step_mm / 2, cfg.step_mm)
    total, count = np.zeros(len(vertices_mm)), np.zeros(len(vertices_mm))
    for classes, cam in views:
        h, w = classes.shape
        base = vertices_mm[ids] @ cam.rotation.T + cam.translation
        ray = -base / np.linalg.norm(base, axis=1, keepdims=True)
        across = np.abs((normals[ids] @ cam.rotation.T * ray).sum(1)) < cfg.across_view
        stepped = vertices_mm[ids, None] + normals[ids, None] * steps[None, :, None]  # (S, K, 3)
        out = stepped @ cam.rotation.T + cam.translation
        u = out[..., 0] / out[..., 2] * cam.focal_px + cam.center_px[0]
        v = out[..., 1] / out[..., 2] * cam.focal_px + cam.center_px[1]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (out[..., 2] > 0)
        hair = inside & (classes[v.astype(int).clip(0, h - 1), u.astype(int).clip(0, w - 1)] == HAIR)
        run = np.cumprod(hair, axis=1).sum(1)  # hair steps in a row from the scalp outward
        thick = np.clip(run - 1, 0, None) * cfg.step_mm
        total[ids[across]] += thick[across]
        count[ids[across]] += 1
    measured = count > 0
    if not measured.any() or (total[measured] > 0).mean() < 0.2:  # no hair seen: leave the head bald
        return np.zeros(len(vertices_mm))
    thickness = np.where(measured, total / np.maximum(count, 1), 0.0)

    # Spread over the scalp: measured vertices hold their value, the edge of the scalp holds 0.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n = len(vertices_mm)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    adjacency = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0
    average = sparse.diags(1 / np.maximum(adjacency.sum(1).A1, 1)) @ adjacency
    free = scalp & ~measured
    for _ in range(cfg.smooth_steps):
        spread = average @ thickness
        thickness = np.where(free, spread, thickness)
        thickness[~scalp] = 0.0
    for _ in range(10):  # a light pass over everything on the scalp, so measured spots do not stick out
        thickness = np.where(scalp, average @ thickness, 0.0)
    return np.clip(thickness, 0, cfg.max_mm)


def grow_hair(vertices_mm: np.ndarray, faces: np.ndarray, thickness_mm: np.ndarray) -> np.ndarray:
    """The head with each vertex moved out along its normal by its hair thickness."""
    normals = trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals
    return vertices_mm + normals * thickness_mm[:, None]
