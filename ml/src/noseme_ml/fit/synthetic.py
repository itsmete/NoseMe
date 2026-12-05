"""Synthetic heads and photos for tests and benchmarks: no real faces, and the true answer is known.

``toy_head`` is a small FLAME stand-in (an ellipsoid with a few shape components) that needs no assets, so the
fitter's tests run in CI. ``render_scene`` projects a head's landmarks through cameras around it, adds
pixel noise, scrambles the points the camera cannot see (MediaPipe guesses those) and writes the iris rings,
exactly the numbers a ``ViewObservation`` holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from noseme_ml.embedding import Embedding, EmbeddingLayer
from noseme_ml.fit.camera import focal_px, look_at, project, so3_exp
from noseme_ml.fit.frame import Anchors
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.scale import IRIS_RADIUS_MM, IRIS_RING
from noseme_ml.flame import Flame, FlameData


def toy_head(n_landmarks: int = 300, seed: int = 0, landmark_ids: np.ndarray | None = None):
    """A 90 mm ellipsoid head (meters in the data, like FLAME) with 6 shape and 2 expression components.

    Returns the landmark model, the MediaPipe numbers of its landmark rows, and the two eyeball vertex sets.
    The landmarks sit on the front half, like a face. ``landmark_ids`` gives the MediaPipe number of each
    landmark row (default ``0..n-1``); it may have gaps, like the 105-point seed.
    """
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.09)
    verts, faces = np.asarray(sphere.vertices) * np.array([1.0, 1.2, 1.1]), np.asarray(sphere.faces)
    n = len(verts)
    stretch = [np.eye(3)[c] * verts * 0.05 for c in range(3)]  # width, height and depth of the whole head
    bumps = []
    for center in ([0.0, 0.0, 0.1], [0.04, 0.02, 0.09], [-0.04, 0.02, 0.09]):
        weight = np.exp(-(((verts - np.array(center)) ** 2).sum(1)) / (2 * 0.03**2))
        bumps.append(np.stack([np.zeros(n), np.zeros(n), weight * 0.008], -1))
    jaw = np.stack([np.zeros(n), -np.clip(-verts[:, 1] - 0.03, 0, None) * 0.3, np.zeros(n)], -1)
    shapedirs = np.stack([*stretch, *bumps, jaw, 0.5 * jaw[:, [1, 0, 2]]], -1)
    data = FlameData(
        v_template=verts, shapedirs=shapedirs, faces=faces, j_regressor=np.zeros((5, n)),
        weights=np.zeros((n, 5)), posedirs=np.zeros((n, 3, 36)),
        kintree_table=np.zeros((2, 5), dtype=np.int64), n_shape=6,
    )  # fmt: skip
    rng = np.random.default_rng(seed)
    front = np.flatnonzero(verts[:, 2] > 0.02)
    ids = np.arange(n_landmarks) if landmark_ids is None else np.asarray(landmark_ids)
    face_idx = rng.choice(np.flatnonzero(np.isin(faces, front).all(1)), size=len(ids))
    emb = Embedding(ids, face_idx, rng.dirichlet(np.ones(3), size=len(ids)))
    flame = Flame(data)
    model = LandmarkFlame(flame, EmbeddingLayer(emb, faces))
    eyeballs = {}
    for side, x in (("left", 0.031), ("right", -0.031)):
        distance = np.linalg.norm(verts - np.array([x, 0.03, 0.1]), axis=1)
        eyeballs[side] = np.argsort(distance)[:12]
    return model, emb.landmark_indices, eyeballs


def toy_anchors(model: LandmarkFlame, ids: np.ndarray) -> Anchors:
    """Frame anchors for the toy head: the vertices and landmark numbers nearest to where a face has them."""
    zero_s, zero_e = torch.zeros(6, dtype=model.dtype), torch.zeros(2, dtype=model.dtype)
    verts, points = model.vertices(zero_s, zero_e).numpy(), model.points(zero_s, zero_e).numpy()

    def nearest(table: np.ndarray, spot: list[float]) -> int:
        return int(np.argmin(np.linalg.norm(table - np.array(spot), axis=1)))

    return Anchors(
        tragion_left=nearest(verts, [88.0, -10.0, -30.0]),
        tragion_right=nearest(verts, [-88.0, -10.0, -30.0]),
        lid_left=int(ids[nearest(points, [31.0, 20.0, 80.0])]),
        lid_right=int(ids[nearest(points, [-31.0, 20.0, 80.0])]),
    )


@dataclass
class Scene:
    views: list[ViewObservation]
    shape: torch.Tensor  # true identity coefficients
    expression: torch.Tensor
    vertices: np.ndarray  # true head (FLAME frame, mm), already multiplied by ``size``
    rotation: np.ndarray  # (V, 3, 3) true head-to-camera rotations
    translation: np.ndarray  # (V, 3)


def render_scene(
    model: LandmarkFlame,
    eyeballs: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    azimuths: tuple[float, ...] = (0.0, -45.0, 45.0, -90.0, 90.0),
    noise_px: float = 1.5,
    image_size: tuple[int, int] = (1000, 1333),
    distance: float = 400.0,
    focal_35mm: float = 26.0,
    n_shape: int = 100,
    shape_sigma: float = 1.0,
    size: float = 1.0,
    hidden_noise: float = 0.15,
    bias_mm: float = 0.0,
    jitter: bool = True,
    tilt_rad: float = 0.04,
    pass_focal: bool = True,
) -> Scene:
    """Photos of a random head. ``size`` scales the head and its distance (the pixels do not change).

    ``bias_mm`` moves every landmark by a fixed random offset, the same in all views, as when MediaPipe and
    the embedding disagree about where a point sits on the face. No fit can undo that.
    ``shape_sigma`` is the standard deviation of the true shape coefficients: 1 is a typical head, more gives
    unusual ones.
    """
    dtype, dev = model.dtype, model.mean.device
    k = min(n_shape, model.shape_basis.shape[0])
    shape = torch.zeros(model.shape_basis.shape[0], dtype=dtype, device=dev)
    shape[:k] = torch.as_tensor(rng.standard_normal(k) * shape_sigma, dtype=dtype, device=dev)
    expression = torch.zeros(model.expr_basis.shape[0], dtype=dtype, device=dev)
    verts = model.vertices(shape, expression)
    points, normals = model.points(shape, expression), model.normals(shape, expression)
    points = points + torch.as_tensor(rng.normal(size=points.shape) * bias_mm, dtype=dtype, device=dev)
    rings = {}
    for side, idx in eyeballs.items():
        ball = verts[torch.as_tensor(idx, device=dev)]
        center = ball.mean(0)
        radius = (ball - center).norm(dim=-1).mean()
        forward = torch.sqrt((radius**2 - IRIS_RADIUS_MM**2).clamp_min(0))
        offsets = torch.tensor([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=dtype, device=dev)
        iris_center = center + torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=dev) * forward
        rings[side] = (iris_center, offsets * IRIS_RADIUS_MM)  # a bigger head does not get a bigger iris
    rows = model.layer.landmark_indices.cpu().numpy()  # each landmark goes into its own MediaPipe row
    iris_rows = sorted(r for ring in IRIS_RING.values() for r in ring)
    if np.isin(rows, iris_rows).any():
        raise ValueError("a landmark row is an iris row; the iris rings would overwrite it")
    focal = focal_px(focal_35mm, *image_size)
    center_px = torch.tensor([image_size[0] / 2, image_size[1] / 2], dtype=dtype, device=dev)

    def noise(*dims, scale):
        return torch.as_tensor(rng.normal(size=dims) * scale, dtype=dtype, device=dev)

    views, rots, transes = [], [], []
    for azimuth in azimuths:
        rot, trans = look_at(azimuth + (rng.normal() * 4 if jitter else 0.0), distance * size, dtype)
        rot, trans = rot.to(dev), trans.to(dev)
        if jitter:
            rot = so3_exp(noise(3, scale=tilt_rad)) @ rot
        cam = points * size @ rot.T + trans
        px = project(cam, focal, center_px)
        face = (px - px.median(0).values).norm(dim=-1).median()
        facing = ((normals @ rot.T) * -torch.nn.functional.normalize(cam, dim=-1)).sum(-1)
        hidden = facing < -0.05  # on the far side: MediaPipe guesses these; silhouette points stay good
        px = (
            px
            + noise(*px.shape, scale=noise_px)
            + hidden[:, None] * noise(*px.shape, scale=hidden_noise) * face
        )
        landmarks = np.zeros((478, 3), dtype=np.float32)
        landmarks[rows, :2] = px.cpu().numpy()
        for side, (iris_center, offsets) in rings.items():
            ring = iris_center * size + offsets
            ring_px = project(ring @ rot.T + trans, focal, center_px) + noise(4, 2, scale=noise_px)
            landmarks[list(IRIS_RING[side]), :2] = ring_px.cpu().numpy()
        views.append(ViewObservation(landmarks, image_size, focal_35mm if pass_focal else None))
        rots.append(rot.cpu().numpy())
        transes.append(trans.cpu().numpy())
    return Scene(views, shape, expression, verts.cpu().numpy() * size, np.stack(rots), np.stack(transes))
