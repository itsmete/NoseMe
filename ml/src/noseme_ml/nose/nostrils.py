"""The nostrils: where they open, and how deep the head lets one look into them.

FLAME's nostril is a tube that runs some 10 mm up into the nose. The app lights the head without shadows,
from the camera and from the room around. Seen from below, the tube's walls are seen edge-on, and a surface
seen edge-on reflects the room brightly whatever its color: the nostrils looked like grey pipes, though
the texture is dark in them. A real nostril is dark a few mm in.

So the tube becomes a shallow dish under its own rim (``nostril_offsets``), ``DEPTH_MM`` deep. The dish
faces out of the opening, and a surface seen face-on reflects little of the room: the texture's dark shows
(texture/bake.py). The opening's rim does not move, and no triangle folds over.

``nostril_insides`` finds the inside on FLAME's template, whose nostrils are tubes: the tube's walls face
each other, so a wall's normal meets the nose again a few mm on; and what the walls enclose (the tube's
end) is cut off from the rest of the surface by them. Every head has the same vertices there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

WALL_MM = (7.0, 14.0)  # a normal that meets the nose again this close: fully, not at all a nostril's wall
DEPTH_MM = 2.5  # the nostril's end lies about this far above its opening
GROW_RINGS = 2  # the nose's mask grown by this many vertex rings: the sills and the alar base
REACH_MM = 45.0  # only the triangles this close to the nose are looked at


def neighbors(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    """(n, n) 1 between two vertices that share an edge."""
    a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    return sparse.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).sign()


def normal_hits(points: np.ndarray, normals: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(N,) mm from each point along its normal to the first of the ``triangles`` (M, 3, 3) it meets,
    ``inf`` if none (Moller-Trumbore)."""
    a, first, second = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    out = np.full(len(points), np.inf)
    for i in range(0, len(points), 64):
        start, ray = points[i : i + 64, None] + 0.05 * normals[i : i + 64, None], normals[i : i + 64, None]
        p = np.cross(ray, second[None])
        det = (first[None] * p).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = np.where(np.abs(det) < 1e-9, np.nan, 1 / det)
            off = start - a[None]
            u = (off * p).sum(-1) * inverse
            q = np.cross(off, first[None])
            v = (ray * q).sum(-1) * inverse
            t = (second[None] * q).sum(-1) * inverse
            hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
        out[i : i + 64] = np.where(hit, t, np.inf).min(1)
    return out


def nostril_insides(vertices: np.ndarray, faces: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """(V,) 1 inside the nostrils, 0 outside, with a soft rim a vertex ring wide. ``nose`` (V,) bool: the
    nose's mask. Give it FLAME's template, whose nostrils are tubes: every head has the same vertices."""
    import trimesh

    n = len(vertices)
    normals = np.asarray(trimesh.Trimesh(vertices, faces, process=False).vertex_normals)
    near_of = neighbors(faces, n)
    near = nose.astype(bool).copy()
    for _ in range(GROW_RINGS):
        near |= near_of @ near > 0
    ids = np.flatnonzero(near)
    if len(ids) == 0:
        return np.zeros(n)
    middle = vertices[nose.astype(bool)].mean(0)
    close = np.linalg.norm(vertices[faces].mean(1) - middle, axis=1) < REACH_MM
    reach = normal_hits(vertices[ids], normals[ids], vertices[faces[close]])
    wall = np.zeros(n)
    wall[ids] = np.clip((WALL_MM[1] - reach) / (WALL_MM[1] - WALL_MM[0]), 0, 1)
    # What the walls cut off from the rest of the head: the tubes' ends. The rest reaches the edge of the
    # region looked at, or an open edge of the mesh.
    edges = np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)
    edges, uses = np.unique(edges, axis=0, return_counts=True)
    frontier = np.zeros(n, bool)
    frontier[edges[uses == 1].ravel()] = True
    frontier |= near & (near_of @ ~near > 0)
    keep = np.flatnonzero(wall < 0.5)
    count, label = connected_components(near_of[keep][:, keep], directed=False)
    open_ = np.zeros(count, bool)
    open_[label[frontier[keep]]] = True
    enclosed = np.zeros(n, bool)
    enclosed[keep[~open_[label]]] = True
    inside = np.maximum(wall, enclosed & near)
    degree = np.maximum(np.asarray(near_of.sum(1)).ravel(), 1)
    return 0.5 * inside + 0.5 * (near_of @ inside) / degree


def nostril_offsets(vertices: np.ndarray, faces: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """(V, 3) mm that make each nostril's tube a shallow dish, ``DEPTH_MM`` deep, under its own rim.

    ``inside`` (V,): ``nostril_insides``. Each side's inside is a disk: its rim (the vertices next to the
    outside) stays, and the rest goes where each vertex is the mean of its neighbors (a Tutte embedding:
    no triangle folds over), a film across the rim. That film is then pushed up into the nose, most in
    its middle (a dome that is 0 on the rim), along the rim plane's normal."""
    near_of = neighbors(faces, len(vertices))
    degree = np.asarray(near_of.sum(1)).ravel()
    out = np.zeros_like(vertices)
    disk_all = inside > 0.5
    if not disk_all.any():
        return out
    midline = float(np.median(vertices[disk_all, 0]))
    for sign in (1.0, -1.0):
        disk = disk_all & (sign * (vertices[:, 0] - midline) > 0)
        rim = disk & (near_of @ ~disk_all > 0)
        free = np.flatnonzero(disk & ~rim)
        if len(free) < 5 or rim.sum() < 4:
            continue
        center = vertices[rim].mean(0)
        axis = np.linalg.eigh(np.cov((vertices[rim] - center).T))[1][:, 0]
        axis *= np.sign((vertices[disk].mean(0) - center) @ axis) or 1.0
        inner = near_of[free][:, free]
        system = (sparse.diags(degree[free]) - inner).tocsc()
        fixed = near_of[free] @ np.where(np.isin(np.arange(len(vertices)), free)[:, None], 0.0, vertices)
        film = spsolve(system, fixed).reshape(len(free), 3)
        dome = np.asarray(spsolve(system, np.ones(len(free)))).ravel()
        dome /= max(float(dome.max()), 1e-9)
        out[free] = film + DEPTH_MM * dome[:, None] * axis - vertices[free]
    return out


# --- the photo's nostril, seen from below ---

CONTRAST = 25.0  # grey levels a photo's nostril is darker than the sills around it
STRETCH = (0.7, 1.4)  # the photo's nostril may be this much smaller or larger than the head's


@dataclass
class PhotoNostril:
    """A photo's nostril next to where the head's lands in it, in a window of the photo at (x0, y0)."""

    x0: int
    y0: int
    ours: np.ndarray  # (h, w) bool: where the head's nostril (its inside) lands
    theirs: np.ndarray  # (h, w) bool: the photo's nostril, the dark blob that overlaps ours most
    darkness: np.ndarray  # (h, w) 0 on the sills' skin, 1 in the darkest of the hole, 0 away from it

    def move(self, stretch: tuple[float, float] = STRETCH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(middle, target, matrix)``: a pixel p of the head's nostril goes to target + matrix (p - middle).
        Its middle goes onto the blob's, and its spread (covariance) onto the blob's, the stretch held to
        ``stretch``."""
        ys, xs = np.nonzero(self.ours)
        yb, xb = np.nonzero(self.theirs)
        ours, theirs = np.c_[xs, ys].astype(float), np.c_[xb, yb].astype(float)

        def root(points: np.ndarray, power: float) -> np.ndarray:
            values, vectors = np.linalg.eigh(np.cov(points.T) + 0.25 * np.eye(2))
            return vectors @ np.diag(values**power) @ vectors.T

        matrix = root(theirs, 0.5) @ root(ours, -0.5)
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
        matrix = vectors @ np.diag(values.clip(*stretch)) @ vectors.T
        corner = np.array([self.x0, self.y0], float)
        return ours.mean(0) + corner, theirs.mean(0) + corner, matrix


def photo_nostril(
    grey: np.ndarray, at: np.ndarray, contrast: float = CONTRAST, triangles: np.ndarray | None = None
) -> PhotoNostril | None:
    """The photo's nostril where a nostril of the head lands at pixels ``at`` (N, 2), or None when the
    photo (``grey`` (H, W), 0..255) shows no clear one there. ``triangles`` (M, 3, 2), if given, are the
    head's nostril's triangles in the photo: a few vertices leave gaps between them.

    The photo's nostril is the dark blob near the head's: darker than ``contrast`` between the skin of the
    sills around it and the darkest of the hole, the one that overlaps the head's most, of about its size."""
    import cv2

    h, w = grey.shape
    low, high = at.min(0), at.max(0)
    size = float(max(high - low))
    if size < 6:
        return None
    x0, y0 = (low - 1.5 * size).astype(int).clip(0)
    x1, y1 = int(min(high[0] + 1.5 * size, w)), int(min(high[1] + 1.5 * size, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    ours = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cells = np.round(at - (x0, y0)).astype(int)
    keep = (cells[:, 0] >= 0) & (cells[:, 0] < x1 - x0) & (cells[:, 1] >= 0) & (cells[:, 1] < y1 - y0)
    ours[cells[keep, 1], cells[keep, 0]] = 1
    for corners in [] if triangles is None else np.round(triangles - (x0, y0)).astype(np.int32):
        cv2.fillConvexPoly(ours, corners, 1)
    close = max(3, int(size / 8)) | 1
    ours = cv2.morphologyEx(ours, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    patch = cv2.GaussianBlur(np.float32(grey[y0:y1, x0:x1]), (0, 0), max(size / 40, 0.8))
    near = cv2.dilate(ours, np.ones((int(size) | 1, int(size) | 1), np.uint8)) > 0
    ring = near & ~(cv2.dilate(ours, np.ones((close, close), np.uint8)) > 0)
    if ring.sum() < 20:
        return None
    skin, dark = float(np.median(patch[ring])), float(np.percentile(patch[near], 2))
    if skin - dark < contrast:
        return None
    blob = (near & (patch < dark + 0.45 * (skin - dark))).astype(np.uint8)
    count, labels = cv2.connectedComponents(blob)
    if count < 2:
        return None
    overlap = np.bincount(labels[ours > 0], minlength=count)[1:]
    theirs = labels == 1 + int(np.argmax(overlap))
    if not 0.3 * ours.sum() <= theirs.sum() <= 3.0 * ours.sum():
        return None
    darkness = ((skin - patch) / (skin - dark)).clip(0, 1) * near
    found = PhotoNostril(int(x0), int(y0), ours > 0, theirs, darkness)
    middle, target, _ = found.move()
    return found if np.linalg.norm(target - middle) <= size else None  # not this nostril: too far off
