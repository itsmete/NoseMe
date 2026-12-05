"""Dense MediaPipe to FLAME landmark embedding: build it (register) and use it (landmarks)."""

from noseme_ml.embedding.landmarks import Embedding, EmbeddingLayer
from noseme_ml.embedding.register import (
    FACE_REGIONS,
    build_dense_embedding,
    cross_validate,
    surface_triangles,
    warp_to_flame,
)

__all__ = [
    "FACE_REGIONS",
    "Embedding",
    "EmbeddingLayer",
    "build_dense_embedding",
    "cross_validate",
    "surface_triangles",
    "warp_to_flame",
]
