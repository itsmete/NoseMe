"""Per-vertex offsets in one region of the head (the nose, the eyelids) that put it where the photos show it.

The fit can only give a nose or an eye opening that FLAME's shape space holds. Here every vertex of a region
gets its own offset, from two kinds of data. The midline vertices should lie on the profile line of every
profile photo (one equation along the line's normal). The MediaPipe landmarks inside the region should
project onto their pixels in every photo that sees them. A Laplacian term keeps the offsets smooth, so the
vertices between the data follow, and the offsets fade to zero at the region's border.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from noseme_ml.nose.profile import line_distance, on_outline, project


@dataclass(frozen=True)
class OffsetConfig:
    grow_rings: int = 3  # the region is the mask grown by this many vertex rings
    fade_rings: int = 3  # the offsets fade to zero over this many rings at the region's border
    iterations: int = 4  # rounds of "match the midline to the line, solve"
    sigma_mm: float = 0.5  # how well a profile line is trusted
    outlier_mm: float = 6.0  # a midline point farther than this from the line is not on it (hidden, hair)
    smooth: float = 1.0  # weight of the Laplacian of the offsets
    # The Laplacian's weight along the face's midplane (up-down, front-back), as a share of ``smooth``; across
    # (side to side) it keeps ``smooth``. Under 1 a ridge's profile can bend (a hump, a tip) while it still
    # moves as one piece across.
    along: float = 1.0
    small: float = 0.01  # weight of the offsets themselves
    landmark_sigma_mm: float = 0.7  # how well a MediaPipe landmark is trusted, at the wings
    # Landmark trust ramps from 0 to 1 over this distance from the midline (None: full everywhere). On the
    # nose the landmarks are good for the width, and worse than a profile line for the dorsum and the tip.
    lateral_mm: tuple[float, float] | None = (3.0, 10.0)
    contact_sigma_mm: float = 0.3  # how firmly a landmark is held on the surface it should touch
    facing: float = 0.2  # a landmark counts in a view when its surface faces the camera at least this much

    def __post_init__(self):
        if self.fade_rings > self.grow_rings:  # the fade would reach into the mask and damp its data
            raise ValueError("fade_rings must not be larger than grow_rings")


def _neighbors(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    return sparse.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).sign()


def _directed(vertices: np.ndarray, faces: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """The neighbor matrix split by each edge's direction: (along the midplane, across), weights summing to 1
    per edge (the squared share of the edge's length in y and z, and in x)."""
    near = _neighbors(faces, len(vertices)).tocoo()
    step = vertices[near.col] - vertices[near.row]
    across = step[:, 0] ** 2 / np.maximum((step * step).sum(1), 1e-12)
    shape = near.shape
    return (
        sparse.csr_matrix((1 - across, (near.row, near.col)), shape),
        sparse.csr_matrix((across, (near.row, near.col)), shape),
    )


def _laplace(near: sparse.csr_matrix, region: np.ndarray) -> sparse.csr_matrix:
    """``I - D^-1 W`` of a (weighted) neighbor matrix, on the region's rows and columns."""
    degree = np.asarray(near.sum(1)).ravel()
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 1e-9)
    full = sparse.identity(near.shape[0], format="csr") - sparse.diags(inverse) @ near
    return full[region][:, region]


def region_of(mask: np.ndarray, faces: np.ndarray, config: OffsetConfig) -> tuple[np.ndarray, np.ndarray]:
    """The vertices that may move, and each one's fade: a smooth step over the hop count from outside the
    region. It is 0 only outside, small on the region's outermost ring, and 1 beyond ``fade_rings`` rings."""
    near = _neighbors(faces, len(mask))
    inside = mask.astype(bool)
    for _ in range(config.grow_rings):
        inside = inside | (near @ inside > 0)
    hops, outside = np.full(len(mask), config.fade_rings + 1.0), ~inside
    for ring in range(1, config.fade_rings + 1):  # rings from the border inward
        grown = outside | (near @ outside > 0)
        hops[grown & ~outside] = ring
        outside = grown
    t = hops / (config.fade_rings + 1)
    return np.flatnonzero(inside), (t * t * (3 - 2 * t))[inside]


def _gradient(camera, cam: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """d(pixel . direction) / d(head-frame point), ``(N, 3)``, for camera-space points ``cam``."""
    ray = cam[:, :2] / cam[:, 2:3]
    grad = direction[:, 0, None] * (camera.rotation[0] - ray[:, 0, None] * camera.rotation[2])
    grad += direction[:, 1, None] * (camera.rotation[1] - ray[:, 1, None] * camera.rotation[2])
    return grad * (camera.focal_px / cam[:, 2])[:, None]


def region_offsets(
    vertices: np.ndarray,
    faces: np.ndarray,
    mask: np.ndarray,
    midline: np.ndarray,
    profiles: list,
    landmarks: tuple | None = None,
    config: OffsetConfig | None = None,
    contact=None,
) -> np.ndarray:
    """Offsets ``(V, 3)`` mm to add to ``vertices`` (head frame).

    ``mask`` is the region's vertex mask ``(V,)``, ``midline`` the midline vertex numbers (or any vertices
    whose outline should lie on the lines), ``profiles`` pairs of (camera, profile line in pixels), with
    the line's outward side ``(2,)`` as a third item if known. ``landmarks`` is (corners ``(N, 3)``, weights
    ``(N, 3)``, views): a landmark is a weighted mix of three vertices, and ``views`` pairs a camera with the
    landmarks' pixels. A third item in a view, ``(N, 2)``, weighs each landmark's x and y pixel on its own
    (0 leaves that one out).
    ``contact(points)`` may give, for the landmarks' points, a unit direction, how far each is from a surface
    it should touch along it, and which ones to hold there (the lid margins on the eyeballs).
    """
    cfg = config or OffsetConfig()
    region, fade = region_of(mask, faces, cfg)
    n = len(region)
    slot = np.full(len(vertices), -1)
    slot[region] = np.arange(n)
    rows = midline[slot[midline] >= 0]
    # Rows of the region only: a neighbor outside it has offset zero, which pulls the border to zero.
    if cfg.along == 1.0:
        laplace = _laplace(_neighbors(faces, len(vertices)), region)
        prior = cfg.smooth * (laplace.T @ laplace)
    else:
        along, across = (_laplace(near, region) for near in _directed(vertices, faces))
        prior = cfg.smooth * (cfg.along * (along.T @ along) + across.T @ across)
    prior = prior + cfg.small * sparse.identity(n)
    prior = sparse.kron(prior, sparse.identity(3), format="csr")  # unknowns: x, y, z of each region vertex
    corners, weights, views = landmarks or (np.zeros((0, 3), int), np.zeros((0, 3)), [])
    inside = (slot[corners] >= 0).all(1)  # landmarks that move with the region
    corners, weights = corners[inside], weights[inside]
    trust = np.ones(len(corners))
    if cfg.lateral_mm is not None and len(rows):
        aside = np.abs((vertices[corners] * weights[:, :, None]).sum(1)[:, 0] - np.median(vertices[rows, 0]))
        trust = np.clip((aside - cfg.lateral_mm[0]) / (cfg.lateral_mm[1] - cfg.lateral_mm[0]), 0, 1)
    offsets = np.zeros((n, 3))
    for _ in range(cfg.iterations if profiles or views else 0):
        moved = vertices.copy()
        moved[region] += offsets
        equations = []  # (vertex slots (M, C), d residual / d offset (M, C, 3), residual (M,)) in sigmas
        for camera, line, *outward in profiles:  # a third item: the side of the line the face is not on
            everything, cam = project(camera, moved)
            distance, normal, inner = line_distance(everything[rows], line, *outward)
            mm = cam[rows, 2] / camera.focal_px  # of one pixel, at each point
            keep = inner & (np.abs(distance) * mm < cfg.outlier_mm)
            keep &= on_outline(everything, rows, normal, 2.0 / float(mm.mean()))
            scale = (mm / cfg.sigma_mm)[keep]
            grad = _gradient(camera, cam[rows], normal)[keep] * scale[:, None]
            equations.append((slot[rows[keep], None], grad[:, None], distance[keep] * scale))
        for camera, pixels, *each in views:
            triangle = moved[corners]
            point = (triangle * weights[:, :, None]).sum(1)
            seen, cam = project(camera, point)
            facing = (
                np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]) @ camera.rotation.T
            )
            facing = -(facing * cam).sum(1) / np.linalg.norm(facing, axis=1) / np.linalg.norm(cam, axis=1)
            error = seen - pixels[inside]
            mm = cam[:, 2] / camera.focal_px
            keep = (facing > cfg.facing) & (np.linalg.norm(error, axis=1) * mm < cfg.outlier_mm)
            scale = (mm * trust / cfg.landmark_sigma_mm)[keep]
            for axis in (0, 1):
                along = scale * each[0][inside][keep, axis] if each else scale
                grad = _gradient(camera, cam[keep], np.eye(2)[[axis] * int(keep.sum())]) * along[:, None]
                equations.append(
                    (
                        slot[corners[keep]],
                        grad[:, None] * weights[keep][:, :, None],
                        error[keep, axis] * along,
                    )
                )
        if contact is not None and len(corners):
            direction, gap, keep = contact((moved[corners] * weights[:, :, None]).sum(1))
            grad = direction[keep, None] * weights[keep][:, :, None] / cfg.contact_sigma_mm
            equations.append((slot[corners[keep]], grad, gap[keep] / cfg.contact_sigma_mm))
        row_start, row, col, val, rhs = 0, [], [], [], []
        for slots, grad, residual in equations:
            count, width = slots.shape
            index = row_start + np.arange(count)
            row.append(np.repeat(index, width * 3))
            col.append((3 * slots[:, :, None] + np.arange(3)).ravel())
            val.append(grad.ravel())
            # Solve for the whole offset, not a step: grad . (offset - old offset) = -residual.
            rhs.append(np.einsum("mcx,mcx->m", grad, offsets[slots]) - residual)
            row_start += count
        data = sparse.csr_matrix(
            (np.concatenate(val), (np.concatenate(row), np.concatenate(col))), (row_start, 3 * n)
        )
        solved = spsolve((data.T @ data + prior).tocsc(), data.T @ np.concatenate(rhs))
        offsets = solved.reshape(n, 3) * fade[:, None]
    out = np.zeros_like(vertices)
    out[region] = offsets
    return out
