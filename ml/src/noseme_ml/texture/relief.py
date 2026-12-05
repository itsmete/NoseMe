"""Relief on the hair: more triangles on the scalp, and clumps a few mm high and deep.

FLAME's scalp has a vertex every 12 mm or so: grown out to the hair's outline it is a smooth cap, and no
light can show depth on it. Here every edge between two vertices with hair gets a new vertex at its middle
(one round: about 6 mm apart), rounded by the normals at its ends, and all of them move along their normals
by a clump pattern: locks 1 to 3 cm wide that run down the head, higher and lower by ``amplitude_mm``.

The template's vertices keep their numbers and their order; the new ones come after them, with texture
coordinates at the middle of their edge, so the texture needs no change and the indices in
``landmarks.json`` and ``tools.json`` stay valid. Skin never moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from noseme_ml.export.mesh import UVMesh


@dataclass(frozen=True)
class ReliefSettings:
    amplitude_mm: float = 2.5  # clumps stand this far out of, and lie this far into, the grown hair
    full_mm: float = 12.0  # at full strength where the hair is at least this thick, less where thinner
    clump_mm: tuple[float, float, float] = (11.0, 26.0, 11.0)  # size of a clump across, down and deep
    min_hair_mm: float = 1.0  # a vertex with less hair than this is skin


def hair_shell(
    mesh: UVMesh, vertices_mm: np.ndarray, thickness_mm: np.ndarray, settings: ReliefSettings | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The head to export, from the grown FLAME ``vertices_mm`` (V, 3) and the hair ``thickness_mm`` (V,):
    (positions mm (N + M, 3), unit normals (N + M, 3), uv (N + M, 2), faces (F', 3)). The first N are the
    template's split vertices, in order; the M new ones are the middles of the edges with hair."""
    cfg = settings or ReliefSettings()
    source, faces = np.asarray(mesh.source), np.asarray(mesh.faces)
    n = len(source)
    points, hair = vertices_mm[source], thickness_mm[source]
    normals = np.asarray(trimesh.Trimesh(vertices_mm, source[faces], process=False).vertex_normals)[source]
    haired = hair > cfg.min_hair_mm

    # The edges to cut: both ends have hair. One new vertex per edge of the split mesh.
    ends = np.stack([faces, np.roll(faces, -1, axis=1)], -1)  # (F, 3, 2): edge k runs from corner k
    cut = haired[ends].all(-1)  # (F, 3)
    keys = np.sort(ends, -1) @ np.array([n, 1])
    found, where = np.unique(keys[cut], return_inverse=True)
    middle = np.full(keys.shape, -1)
    middle[cut] = n + where
    a, b = found // n, found % n
    step = points[b] - points[a]
    bend = (-(step * normals[a]).sum(1, keepdims=True) * normals[a]) + (step * normals[b]).sum(
        1, keepdims=True
    ) * normals[b]
    points = np.concatenate([points, (points[a] + points[b]) / 2 + bend / 8])  # rounded, not a flat facet
    hair = np.concatenate([hair, (hair[a] + hair[b]) / 2])
    uv = np.concatenate([mesh.uv, (mesh.uv[a] + mesh.uv[b]) / 2])
    welded = np.concatenate([source, len(vertices_mm) + _same(np.sort(source[np.stack([a, b], 1)], 1))])
    faces = _cut_faces(faces, middle)

    normals = np.asarray(trimesh.Trimesh(_first(points, welded), welded[faces], process=False).vertex_normals)
    normals = normals[welded]
    strength = cfg.amplitude_mm * np.clip(hair / cfg.full_mm, 0, 1)
    points = points + normals * (strength * clumps(points / np.array(cfg.clump_mm)))[:, None]
    # The nose tip stays the front-most point of the head (the web takes the largest z as the tip).
    is_hair = np.concatenate([haired, np.ones(len(found), bool)])
    front = points[~is_hair, 2].max() - 1.0 if (~is_hair).any() else np.inf
    points[is_hair, 2] = np.minimum(points[is_hair, 2], front)
    after = np.asarray(trimesh.Trimesh(_first(points, welded), welded[faces], process=False).vertex_normals)
    return points, after[welded], uv, faces


def _same(rows: np.ndarray) -> np.ndarray:
    """(M,) a number per row of (M, 2), the same for equal rows: the two copies of a seam edge's middle."""
    return np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)


def _first(values: np.ndarray, welded: np.ndarray) -> np.ndarray:
    """Per-welded-vertex values from per-split-vertex ones (the copies of a vertex hold the same)."""
    out = np.zeros((int(welded.max()) + 1, values.shape[1]))
    out[welded] = values
    return out


def _cut_faces(faces: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """Faces (F, 3) with ``middle`` (F, 3) the new vertex on the edge from each corner (-1: not cut), cut
    into 1, 2, 3 or 4 so that no new vertex is left hanging on an uncut neighbor."""
    count = (middle >= 0).sum(1)
    out = [faces[count == 0]]
    order = np.arange(3)
    for cuts in (1, 2, 3):
        f, m = faces[count == cuts], middle[count == cuts]
        if cuts == 1:  # turn the face so the cut edge is the first
            turn = np.argmax(m >= 0, axis=1)
        elif cuts == 2:  # so the uncut edge is the last
            turn = (np.argmax(m < 0, axis=1) + 1) % 3
        else:
            turn = np.zeros(len(f), int)
        index = (turn[:, None] + order) % 3
        (v0, v1, v2), (m0, m1, m2) = np.take_along_axis(f, index, 1).T, np.take_along_axis(m, index, 1).T
        if cuts == 1:
            parts = [(v0, m0, v2), (m0, v1, v2)]
        elif cuts == 2:
            parts = [(m0, v1, m1), (v0, m0, m1), (v0, m1, v2)]
        else:
            parts = [(v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2)]
        out += [np.stack(part, 1) for part in parts]
    return np.concatenate(out)


def clumps(cells: np.ndarray, seed: int = 0) -> np.ndarray:
    """(N,) smooth noise in about -1..1 at points (N, 3) given in clump sizes: random values on a lattice,
    blended between its corners. The same point always gets the same value."""
    table = np.random.default_rng(seed).uniform(-1, 1, (32, 32, 32))
    base = np.floor(cells).astype(int)
    t = cells - base
    t = t * t * (3 - 2 * t)
    out = np.zeros(len(cells))
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(np.array(corner), t, 1 - t), axis=1)
        at = (base + corner) % 32
        out += weight * table[at[:, 0], at[:, 1], at[:, 2]]
    return 1.6 * out
