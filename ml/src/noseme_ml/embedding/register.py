"""Register MediaPipe's canonical face mesh to the FLAME template and read off a dense embedding.

Steps: (1) a similarity transform from the known correspondences (the 105-point seed), (2) a smooth non-rigid
warp (thin-plate spline) on the same correspondences, (3) the closest point of every warped canonical vertex
on
the FLAME face triangles, stored as triangle plus barycentric weights. Units: FLAME meters.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator

from noseme_ml.embedding.geometry import closest_points_on_triangles, similarity_transform
from noseme_ml.embedding.landmarks import Embedding

# FLAME regions the MediaPipe face mesh can land on (the jaw outline and brows included), no ears or scalp.
FACE_REGIONS = ("face", "eye_region", "lips", "nose", "forehead")


def surface_triangles(faces: np.ndarray, masks: dict[str, np.ndarray], regions=FACE_REGIONS) -> np.ndarray:
    """Indices of the triangles whose three vertices all lie in the union of the named mask regions."""
    inside = np.zeros(faces.max() + 1, dtype=bool)
    inside[np.concatenate([masks[name] for name in regions])] = True
    return np.flatnonzero(inside[faces].all(1))


def warp_to_flame(
    canonical: np.ndarray,
    seed_ids: np.ndarray,
    seed_points: np.ndarray,
    kernel: str = "thin_plate_spline",
    smoothing: float = 1e-6,
) -> np.ndarray:
    """Move all canonical vertices (N, 3) onto the head, given ``canonical[seed_ids] <-> seed_points``."""
    scale, rot, trans = similarity_transform(canonical[seed_ids], seed_points)
    placed = scale * canonical @ rot.T + trans
    offsets = seed_points - placed[seed_ids]
    spline = RBFInterpolator(placed[seed_ids], offsets, kernel=kernel, smoothing=smoothing, degree=1)
    return placed + spline(placed)


def snap_to_surface(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, triangle_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest surface point of each point: triangle id, barycentric weights, distance (FLAME units)."""
    local, bary, dist = closest_points_on_triangles(points, vertices[faces[triangle_ids]])
    return triangle_ids[local], bary, dist


def build_dense_embedding(
    canonical: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    seed: Embedding,
    triangle_ids: np.ndarray,
    **warp_options,
) -> tuple[Embedding, np.ndarray]:
    """Embedding of every canonical vertex, and how far (m) each warped point was from the surface."""
    if np.ptp(vertices, axis=0).max() > 2.0:
        raise ValueError("the FLAME template must be in meters")
    warped = warp_to_flame(canonical, seed.landmark_indices, seed.points(vertices, faces), **warp_options)
    face_idx, bary, dist = snap_to_surface(warped, vertices, faces, triangle_ids)
    return Embedding(np.arange(len(canonical)), face_idx, bary), dist


def cross_validate(
    canonical: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    seed: Embedding,
    triangle_ids: np.ndarray,
    folds: int = 5,
    **warp_options,
) -> np.ndarray:
    """Hold out a fifth of the seed at a time, rebuild without it, and measure the held-out points (mm).

    This is the honest check of the warp: points that were not used to build it land this far from where the
    seed says they belong.
    """
    seed_points = seed.points(vertices, faces)
    order = np.random.default_rng(0).permutation(len(seed.landmark_indices))
    errors = np.zeros(len(order))
    for k in range(folds):
        test = order[k::folds]
        train = np.setdiff1d(order, test)
        warped = warp_to_flame(canonical, seed.landmark_indices[train], seed_points[train], **warp_options)
        tri, bary, _ = snap_to_surface(warped[seed.landmark_indices[test]], vertices, faces, triangle_ids)
        got = (vertices[faces[tri]] * bary[:, :, None]).sum(1)
        errors[test] = np.linalg.norm(got - seed_points[test], axis=1) * 1000.0
    return errors
