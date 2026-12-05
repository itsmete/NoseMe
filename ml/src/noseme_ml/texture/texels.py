"""Where each texel of the UV map lies on the head: one triangle and three barycentric weights.

The FLAME template has one fixed UV layout, so this map is the same for every person and is built once, at
warmup. Texel (row r, column c) of an S x S texture is the point u = (c + 0.5) / S, v = 1 - (r + 0.5) / S:
the template's v points up, PNG rows point down (see ``export.mesh``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noseme_ml.export.mesh import UVMesh

TEXTURE_SIZE = 2048  # texture.png is TEXTURE_SIZE x TEXTURE_SIZE: about 3.8 million texels cover the head


@dataclass(frozen=True)
class TexelMap:
    size: int  # the texture is size x size
    index: np.ndarray  # (T,) flat texel index (row * size + column) of each covered texel
    corners: np.ndarray  # (T, 3) split-vertex indices of the triangle the texel lies in
    bary: np.ndarray  # (T, 3) float32 weights of those corners, summing to 1

    def on_surface(self, per_split_vertex: np.ndarray) -> np.ndarray:
        """Interpolate per-split-vertex values (N, D) to the covered texels (T, D)."""
        return np.einsum("tk,tkd->td", self.bary, per_split_vertex[self.corners])


def build_texel_map(mesh: UVMesh, size: int = TEXTURE_SIZE) -> TexelMap:
    """Rasterize the UV triangles: every texel whose center lies in a triangle (the first one wins)."""
    owner = np.full(size * size, -1, dtype=np.int64)
    weights = np.zeros((size * size, 3), dtype=np.float32)
    corner_px = mesh.uv[mesh.faces] * [size, -size] + [-0.5, size - 0.5]  # (F, 3, 2) in texel centers
    for f, (a, b, c) in enumerate(corner_px):
        lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), size - 1)
        if (hi < lo).any():
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w2 = 1 - w0 - w1
        flat = ys * size + xs
        take = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (owner[flat] < 0)
        owner[flat[take]] = f
        weights[flat[take]] = np.stack([w0[take], w1[take], w2[take]], -1)
    index = np.flatnonzero(owner >= 0)
    bary = np.clip(weights[index], 0, 1)
    bary /= bary.sum(1, keepdims=True)
    corners = mesh.faces[owner[index]].astype(np.int32)
    return TexelMap(size, index.astype(np.int32), corners, bary.astype(np.float32))
