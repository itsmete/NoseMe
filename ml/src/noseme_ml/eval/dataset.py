"""Synthetic FLAME heads with known truth, for the accuracy set of issue 223.

``make_scene(world, seed, i)`` is one head: its conditions and its photos' landmarks. The set is FLAME-derived
data and lives under ``data/`` (gitignored), never in Git, a PR or an issue.

Head ``i`` depends on ``(seed, i)`` only. The discrete conditions go round in a fixed order of 24 cells
(3 noise levels x 2 biases x focal known or not x 3 or 5 views), so any prefix of the set is balanced; head
size and the shape spread are drawn from the head's own random stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noseme_ml.eval.harness import (
    BASE_VIEWS,
    DISTANCE_MM,
    FOCAL_35MM,
    PROFILE_VIEWS,
    VIEW_AZIMUTH,
    World,
)
from noseme_ml.eval.metrics import aligned
from noseme_ml.fit.synthetic import Scene, render_scene

VIEWS = (*BASE_VIEWS, *PROFILE_VIEWS)  # a head with 3 views has the first three
NOISE_PX, BIAS_MM, VIEW_COUNTS = (0.5, 1.5, 3.0), (0.0, 1.0), (3, 5)
SIZE_RANGE, SPREAD_SHARE, SPREAD_MAX = (0.9, 1.1), 1 / 3, 2.0  # a third of the heads have wider shapes
N_SHAPE, IMAGE_SIZE = 100, (1000, 1333)  # the true heads use the first 100 shape PCs


@dataclass(frozen=True)
class Condition:
    noise_px: float
    bias_mm: float
    pass_focal: bool  # the EXIF focal is given to the fitter
    n_views: int
    size: float
    shape_sigma: float  # the true shape coefficients are drawn from N(0, sigma^2)


def condition_of(rng: np.random.Generator, i: int) -> Condition:
    """Head ``i``'s conditions: cell ``i % 24`` for the discrete ones, then ``rng`` for size and spread."""
    cell = i % (len(NOISE_PX) * len(BIAS_MM) * 2 * len(VIEW_COUNTS))
    cell, noise = divmod(cell, len(NOISE_PX))
    cell, bias = divmod(cell, len(BIAS_MM))
    cell, focal = divmod(cell, 2)
    size = float(rng.uniform(*SIZE_RANGE))
    wide = rng.random() < SPREAD_SHARE
    sigma = float(rng.uniform(1.0, SPREAD_MAX)) if wide else 1.0
    return Condition(NOISE_PX[noise], BIAS_MM[bias], focal == 0, VIEW_COUNTS[cell], size, sigma)


def nose_distance(truth: np.ndarray, mean: np.ndarray, face: np.ndarray, nose: np.ndarray) -> float:
    """How far a head's nose is from the mean nose (mm): mean vertex distance over ``nose``, after the mean
    head is moved rigidly onto the truth on ``face``. Both heads are ``(V, 3)``, the truth at size 1."""
    moved = aligned(mean, truth, "rigid", face)
    return float(np.linalg.norm(moved[nose] - truth[nose], axis=-1).mean())


def make_scene(world: World, seed: int, i: int) -> tuple[Scene, Condition]:
    """The photos of head ``i``: its conditions and ``render_scene``. Depends on ``(seed, i)`` only."""
    rng = np.random.default_rng([seed, i])
    cond = condition_of(rng, i)
    scene = render_scene(
        world.model,
        world.eyeballs,
        rng,
        azimuths=tuple(VIEW_AZIMUTH[v] for v in VIEWS[: cond.n_views]),
        noise_px=cond.noise_px,
        bias_mm=cond.bias_mm,
        pass_focal=cond.pass_focal,
        size=cond.size,
        n_shape=N_SHAPE,
        shape_sigma=cond.shape_sigma,
        image_size=IMAGE_SIZE,
        distance=DISTANCE_MM,
        focal_35mm=FOCAL_35MM,
    )
    return scene, cond
