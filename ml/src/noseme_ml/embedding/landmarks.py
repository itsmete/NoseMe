"""A landmark embedding: where each MediaPipe point sits on the FLAME surface, and the layer that reads it.

A point is a FLAME triangle plus barycentric weights, so it follows the head through any shape change.
The npz uses the key names of the SMIRK file (``landmark_indices``, ``lmk_face_idx``, ``lmk_b_coords``), so
the 105-point seed and our dense file load the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Embedding:
    landmark_indices: np.ndarray  # (N,) MediaPipe index of each row
    face_idx: np.ndarray  # (N,) FLAME triangle
    bary: np.ndarray  # (N, 3) barycentric weights in that triangle

    def points(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """The embedded points (N, 3) on a mesh with this topology."""
        return (vertices[faces[self.face_idx]] * self.bary[:, :, None]).sum(1)

    def save(self, path: str | Path, **notes: str) -> None:
        np.savez(
            path,
            landmark_indices=self.landmark_indices.astype(np.int64),
            lmk_face_idx=self.face_idx.astype(np.uint32),
            lmk_b_coords=self.bary.astype(np.float64),
            **{key: np.asarray(text) for key, text in notes.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> Embedding:
        with np.load(path) as z:
            return cls(
                landmark_indices=z["landmark_indices"].astype(np.int64),
                face_idx=z["lmk_face_idx"].astype(np.int64),
                bary=z["lmk_b_coords"].astype(np.float64),
            )


class EmbeddingLayer(nn.Module):
    """``(B, V, C)`` per-vertex values (positions, normals) to ``(B, N, C)`` per-landmark values."""

    def __init__(self, embedding: Embedding, faces: np.ndarray | torch.Tensor):
        super().__init__()
        faces = torch.as_tensor(np.asarray(faces), dtype=torch.long)
        self.register_buffer("landmark_indices", torch.as_tensor(embedding.landmark_indices))
        self.register_buffer("corners", faces[torch.as_tensor(embedding.face_idx)])  # (N, 3)
        self.register_buffer("bary", torch.as_tensor(embedding.bary, dtype=torch.float32))  # (N, 3)

    def forward(self, per_vertex: torch.Tensor) -> torch.Tensor:
        return (per_vertex[:, self.corners] * self.bary[None, :, :, None]).sum(2)
