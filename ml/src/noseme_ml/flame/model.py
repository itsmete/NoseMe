"""FLAME in torch: identity shape plus expression on the neutral head, batched, differentiable.

The jaw, neck and eyes stay in their rest pose (the pose blend shapes and skinning are left out): the photos
ask for a neutral, closed mouth, and a global rigid pose is a camera matter handled by the caller.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from noseme_ml.doctor import assets_dir
from noseme_ml.flame.io import FlameData, load_flame, load_masks

MM = 1000.0  # the file is in meters, the product (JSON, sliders, fits) in millimeters


class Flame(nn.Module):
    """``vertices = template + shape @ shape_dirs + expression @ expression_dirs``, in ``unit_scale`` m.

    The default scale is millimeters. Coefficients may be shorter than the stored basis: only the leading
    ones are used. Everything is precomputed once as buffers, so ``.to("cuda")`` is the whole setup.
    """

    def __init__(self, data: FlameData, unit_scale: float = MM):
        super().__init__()
        n_vert = data.v_template.shape[0]
        self.n_shape, self.n_expression = data.n_shape, data.n_expression
        self.register_buffer("template", torch.as_tensor(data.v_template * unit_scale, dtype=torch.float32))
        dirs = np.moveaxis(data.shapedirs * unit_scale, 2, 0).reshape(-1, n_vert * 3)  # (K, V*3)
        self.register_buffer("shape_dirs", torch.as_tensor(dirs[: data.n_shape], dtype=torch.float32))
        self.register_buffer("expression_dirs", torch.as_tensor(dirs[data.n_shape :], dtype=torch.float32))
        self.register_buffer("faces", torch.as_tensor(data.faces, dtype=torch.long))
        self.register_buffer("j_regressor", torch.as_tensor(data.j_regressor, dtype=torch.float32))

    @property
    def n_vertices(self) -> int:
        return self.template.shape[0]

    def forward(self, shape: torch.Tensor | None = None, expression: torch.Tensor | None = None):
        """Vertices (B, V, 3). ``shape`` is (B, <=300), ``expression`` (B, <=100); ``None`` means zero."""
        offset = self.template.reshape(1, -1)
        if shape is not None:
            offset = offset + shape.to(offset.dtype) @ self.shape_dirs[: shape.shape[-1]]
        if expression is not None:
            offset = offset + expression.to(offset.dtype) @ self.expression_dirs[: expression.shape[-1]]
        return offset.reshape(-1, self.n_vertices, 3)

    def joints(self, vertices: torch.Tensor) -> torch.Tensor:
        """The five FLAME joints (global, neck, jaw, left eye, right eye) of the given vertices, (B, 5, 3)."""
        return self.j_regressor @ vertices


def rigid(vertices: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """``R v + t`` for (B, V, 3) vertices, (B, 3, 3) rotations and (B, 3) translations."""
    return vertices @ rotation.transpose(-1, -2) + translation[:, None]


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Unit vertex normals (B, V, 3), area weighted, pointing out for counter-clockwise faces."""
    tri = vertices[:, faces]  # (B, F, 3, 3)
    face_normal = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1)  # 2 x area
    normals = torch.zeros_like(vertices)
    for corner in range(3):
        normals.index_add_(1, faces[:, corner], face_normal)
    return torch.nn.functional.normalize(normals, dim=-1)


def vertex_mask(indices: np.ndarray | torch.Tensor, n_vertices: int, device=None) -> torch.Tensor:
    """Boolean (V,) mask from a vertex index list, for example ``masks["nose"]``."""
    mask = torch.zeros(n_vertices, dtype=torch.bool, device=device)
    mask[torch.as_tensor(np.asarray(indices), device=device)] = True
    return mask


@lru_cache(maxsize=4)
def load_default(device: str = "cpu", assets: str | None = None) -> tuple[Flame, dict[str, torch.Tensor]]:
    """The FLAME 2023 Open model and its masks from ``assets/flame``, built once per device."""
    folder = Path(assets) if assets else assets_dir()
    model = Flame(load_flame(folder / "flame" / "flame2023_Open.pkl")).to(device)
    masks = {
        name: vertex_mask(idx, model.n_vertices, device)
        for name, idx in load_masks(folder / "flame" / "FLAME_masks.pkl").items()
    }
    return model, masks
