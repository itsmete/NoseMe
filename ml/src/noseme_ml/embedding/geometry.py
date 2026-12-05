"""Small numpy geometry helpers for registering one face mesh to another."""

from __future__ import annotations

import numpy as np


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (Umeyama): ``dst ~ s * src @ R.T + t`` with ``R`` a proper rotation."""
    mx, my = src.mean(0), dst.mean(0)
    xc, yc = src - mx, dst - my
    u, sig, vt = np.linalg.svd(yc.T @ xc / len(src))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ flip @ vt
    scale = float((sig * np.diag(flip)).sum() / xc.var(0).sum())
    return scale, rot, my - scale * rot @ mx


def closest_points_on_triangles(
    points: np.ndarray, tri_vertices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point on a triangle soup for every query point (brute force, Ericson's method).

    ``points`` is (P, 3), ``tri_vertices`` is (T, 3, 3). Returns the triangle index (P,), the barycentric
    coordinates of the closest point in that triangle (P, 3) and the distance (P,).
    """
    a, b, c = (tri_vertices[:, i][None] for i in range(3))  # (1, T, 3)
    p = points[:, None]  # (P, 1, 3)
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4

    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1.0 / (va + vb + vc)
        v_in, w_in = vb * inside, vc * inside
        v_ab, w_ac = d1 / (d1 - d3), d2 / (d2 - d6)
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    # Start with the interior case, then let the vertex and edge regions override it, in Ericson's order.
    v, w = v_in.copy(), w_in.copy()
    cases = [
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), 1 - w_bc, w_bc),  # edge bc
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.zeros_like(v), w_ac),  # edge ac
        ((d6 >= 0) & (d5 <= d6), np.zeros_like(v), np.ones_like(v)),  # vertex c
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), v_ab, np.zeros_like(v)),  # edge ab
        ((d3 >= 0) & (d4 <= d3), np.ones_like(v), np.zeros_like(v)),  # vertex b
        ((d1 <= 0) & (d2 <= 0), np.zeros_like(v), np.zeros_like(v)),  # vertex a
    ]
    for mask, vv, ww in cases:
        v, w = np.where(mask, vv, v), np.where(mask, ww, w)
    bary = np.stack([1 - v - w, v, w], -1)  # (P, T, 3)
    closest = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    dist = np.nan_to_num(np.linalg.norm(closest - p, axis=-1), nan=np.inf)  # degenerate triangles lose
    best = dist.argmin(1)
    rows = np.arange(len(points))
    return best, bary[rows, best], dist[rows, best]
