"""FLAME seen only through the landmark points: linear in the shape and expression coefficients.

Every embedded landmark is a barycentric mix of three vertices: its position is ``mean + B @ coefficients``.
The bases are computed once. The fit then never touches the 5023 vertices except to get normals.
"""

from __future__ import annotations

import torch

from noseme_ml.embedding import EmbeddingLayer
from noseme_ml.flame import Flame, vertex_normals


class LandmarkFlame:
    """Landmark positions (N, 3) and normals for given coefficients, float64, in the FLAME unit (mm)."""

    def __init__(self, flame: Flame, layer: EmbeddingLayer, dtype=torch.float64):
        self.flame, self.layer, self.dtype = flame, layer, dtype
        self.fit_graphs: dict = {}  # CUDA graphs of the fit and their buffers, kept by fit.multiview
        n_vert = flame.n_vertices
        with torch.no_grad():
            self.mean = layer(flame.template[None])[0].to(dtype)  # (N, 3)
            self.shape_basis = layer(flame.shape_dirs.reshape(-1, n_vert, 3)).to(dtype)  # (K, N, 3)
            self.expr_basis = layer(flame.expression_dirs.reshape(-1, n_vert, 3)).to(dtype)  # (E, N, 3)

    @property
    def n_landmarks(self) -> int:
        return self.mean.shape[0]

    def points(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """(N, 3) from ``shape`` (<= K,) and ``expression`` (<= E,)."""
        out = self.mean + torch.einsum("k,knc->nc", shape, self.shape_basis[: len(shape)])
        return out + torch.einsum("k,knc->nc", expression, self.expr_basis[: len(expression)])

    def vertices(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """The full head (V, 3) for the same coefficients."""
        return self.flame(shape[None].float(), expression[None].float())[0].to(self.dtype)

    @torch.no_grad()
    def normals(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """Unit surface normals (N, 3) at the landmarks."""
        verts = self.flame(shape[None].float(), expression[None].float())
        per_vertex = vertex_normals(verts, self.flame.faces)
        return torch.nn.functional.normalize(self.layer(per_vertex)[0], dim=-1).to(self.dtype)
