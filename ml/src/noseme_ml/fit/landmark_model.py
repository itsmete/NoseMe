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

    def __init__(self, flame: Flame, layer: EmbeddingLayer, dtype=torch.float64, offset=None, shape_map=None):
        """The two calibrations of ``noseme_ml.learn.bias``, both optional. ``offset`` (N, 3) mm moves each
        landmark off the surface to where MediaPipe reads it on average: ``points`` has it,
        ``surface_points`` does not. ``shape_map`` (n_in + 1, n_out) turns the fitted shape coefficients into
        the likeliest true ones (a last row for the constant); ``fit_views`` applies it."""
        self.flame, self.layer, self.dtype = flame, layer, dtype
        self.shape_map = shape_map
        if shape_map is not None:
            self.shape_map = torch.as_tensor(shape_map, dtype=dtype).to(flame.faces.device)
        self.fit_graphs: dict = {}  # CUDA graphs of the fit and their buffers, kept by fit.multiview
        n_vert = flame.n_vertices
        with torch.no_grad():
            self.mean = layer(flame.template[None])[0].to(dtype)  # (N, 3)
            if offset is not None:
                self.mean += torch.as_tensor(offset, dtype=dtype, device=self.mean.device)
            self.shape_basis = layer(flame.shape_dirs.reshape(-1, n_vert, 3)).to(dtype)  # (K, N, 3)
            self.expr_basis = layer(flame.expression_dirs.reshape(-1, n_vert, 3)).to(dtype)  # (E, N, 3)

    @property
    def n_landmarks(self) -> int:
        return self.mean.shape[0]

    def points(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """(N, 3) from ``shape`` (<= K,) and ``expression`` (<= E,)."""
        out = self.mean + torch.einsum("k,knc->nc", shape, self.shape_basis[: len(shape)])
        return out + torch.einsum("k,knc->nc", expression, self.expr_basis[: len(expression)])

    def surface_points(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """The embedded points (N, 3) on the head's surface itself, without ``offset``: the frame's lids."""
        return self.layer(self.vertices(shape, expression)[None])[0]

    def vertices(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """The full head (V, 3) for the same coefficients."""
        return self.flame(shape[None].float(), expression[None].float())[0].to(self.dtype)

    @torch.no_grad()
    def normals(self, shape: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        """Unit surface normals (N, 3) at the landmarks."""
        verts = self.flame(shape[None].float(), expression[None].float())
        per_vertex = vertex_normals(verts, self.flame.faces)
        return torch.nn.functional.normalize(self.layer(per_vertex)[0], dim=-1).to(self.dtype)
