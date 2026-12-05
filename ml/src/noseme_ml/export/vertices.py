"""The vertex table: the 17 named points as FLAME vertex numbers, and FLAME to GLB index helpers.

One place for every module that names a vertex (``landmarks.json``, the measurements of #6, the tools of #10).
The points were picked once on the FLAME mean head in the contract head frame, by the rules in the reasons
below, and are stored as numbers like the frame anchors in ``fit/frame.py``. All are approximations (a
smooth mean head has no real nasal break, and FLAME has about 4 mm between vertices): see ``LANDMARK_RULES``.

"Midline" means a vertex that is its own mirror image across FLAME's x = 0 plane. The mean head is a little
asymmetric, so a left/right pair is a vertex and its mirror partner, picked on the left (+X) side.
"MediaPipe landmark k" means the FLAME vertex nearest to the dense embedding's point k on the mean head.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.export.mesh import UVMesh
from noseme_ml.fit.frame import DEFAULT_ANCHORS

LANDMARK_RULES = "template rules v0, approximate"  # goes into report.json versions

LANDMARKS: dict[str, tuple[int, str]] = {  # name: (FLAME vertex, why this vertex)
    "glabella": (3540, "most forward midline vertex of the forehead above the nose root"),
    "nasion": (
        3542,
        "midline vertex with the smallest Z between the glabella and the nose mask: the root dip",
    ),
    "rhinion": (3521, "midline dorsum vertex 60 percent of the way (in height) from nasion to pronasale"),
    "supratip": (3508, "midline dorsum vertex 85 percent of the way (in height) from nasion to pronasale"),
    "pronasale": (3526, "most forward (largest Z) midline vertex of the nose mask"),
    "columella": (3563, "midline vertex halfway in height between pronasale and subnasale"),
    "subnasale": (3556, "first midline vertex below the nose mask, where the columella meets the lip"),
    "alar_left": (1607, "outermost nose-mask vertex in the nostril rows, at most 8 mm behind subnasale in Z"),
    "alar_right": (2743, "mirror partner of alar_left"),
    "alar_crease_left": (1623, "MediaPipe landmark 327: the base of the ala where it meets the cheek"),
    "alar_crease_right": (2751, "mirror partner of alar_crease_left (MediaPipe landmark 98)"),
    "labrale_superius": (3541, "midline MediaPipe landmark 0: the top edge of the upper lip"),
    "pogonion": (3499, "most forward midline vertex of the chin below the lips mask"),
    "endocanthion_left": (1369, "MediaPipe landmark 362: inner corner of the person's left eye"),
    "endocanthion_right": (2518, "mirror partner of endocanthion_left (MediaPipe landmark 133)"),
    "tragion_left": (DEFAULT_ANCHORS.tragion_left, "fit.frame anchor: front edge of the ear canal (origin)"),
    "tragion_right": (
        DEFAULT_ANCHORS.tragion_right,
        "fit.frame anchor: front edge of the ear canal (origin)",
    ),
}


def expand_to_copies(
    mesh: UVMesh, flame_indices: np.ndarray, weights: np.ndarray, vectors: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """GLB indices, weights and vectors of every split copy of the given FLAME vertices.

    Contract section 1: copies of one vertex carry the same weight, so the surface never cracks at a UV seam.
    Each FLAME vertex gives one entry per copy with its own weight and vector, sorted by GLB index.
    """
    flame_indices = np.asarray(flame_indices, dtype=np.int64)
    if len(np.unique(flame_indices)) != len(flame_indices):
        raise ValueError("a FLAME vertex is listed twice")
    n_flame = int(mesh.source.max()) + 1
    weight_of = np.zeros(n_flame)
    weight_of[flame_indices] = weights
    glb = np.flatnonzero(np.isin(mesh.source, flame_indices))
    if vectors is None:
        return glb, weight_of[mesh.source[glb]], None
    vector_of = np.zeros((n_flame, 3))
    vector_of[flame_indices] = vectors
    return glb, weight_of[mesh.source[glb]], vector_of[mesh.source[glb]]
