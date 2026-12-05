"""``views.json``, ``landmarks.json`` and ``tools.json`` (docs/ML_INTERFACE.md sections 3, 6 and 7).

All lengths are millimeters in the head frame. Vertex indices are GLB indices (``mesh.first_copy``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from noseme_ml.export.mesh import UVMesh
from noseme_ml.export.vertices import LANDMARKS

FOV_DEG = 20.0
DISTANCE_MM = 900.0
BELOW_ELEVATION_DEG = 50.0  # the "below" camera looks up at the nose from this far under the horizon
# id, Turkish label, English label, azimuth in degrees (positive: the camera stands on the person's left)
VIEWS = (
    ("front", "Ön", "Front", 0.0),
    ("right45", "Sağ çapraz", "Right 45", -45.0),
    ("left45", "Sol çapraz", "Left 45", 45.0),
    ("right90", "Sağ profil", "Right profile", -90.0),
    ("left90", "Sol profil", "Left profile", 90.0),
    ("below", "Alt", "Below", 0.0),
)


def views_doc(target_mm: np.ndarray) -> dict:
    """The 6 cameras: same field of view and distance, all looking at ``target_mm`` with +Y up."""
    views = []
    for view_id, tr, en, azimuth in VIEWS:
        elevation = -BELOW_ELEVATION_DEG if view_id == "below" else 0.0
        a, e = math.radians(azimuth), math.radians(elevation)
        offset = DISTANCE_MM * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
        views.append(
            {
                "id": view_id,
                "label": {"tr": tr, "en": en},
                "position": [round(float(c), 1) for c in target_mm + offset],
                "target": [round(float(c), 1) for c in target_mm],
                "up": [0, 1, 0],
            }
        )
    return {"version": "1.0", "units": "mm", "fov_deg": FOV_DEG, "views": views}


def landmarks_doc(flame_vertices_mm: np.ndarray, mesh: UVMesh) -> dict:
    """The 17 named points: GLB index of the first split copy and the position in mm."""
    first = mesh.first_copy(len(flame_vertices_mm))
    points = {
        name: {
            "index": int(first[vertex]),
            "position": [round(float(c), 3) for c in flame_vertices_mm[vertex]],
        }
        for name, (vertex, _) in LANDMARKS.items()
    }
    return {"version": "1.0", "units": "mm", "points": points}


def tools_doc(vertex_count: int, tools: Sequence[dict] = ()) -> dict:
    """``tools`` as ``tools.build.build_tools`` gives them; none leaves the list empty."""
    return {
        "version": "1.0",
        "units": {"length": "mm", "angle": "deg"},
        "mesh": {"file": "head.glb", "vertex_count": vertex_count},
        "tools": list(tools),
    }


def write_json_files(
    out_dir: Path,
    mesh: UVMesh,
    flame_vertices_mm: np.ndarray,
    tools: Sequence[dict] = (),
    vertex_count: int | None = None,
) -> None:
    """Write ``landmarks.json``, ``views.json`` and ``tools.json``; views aim at the nose."""
    landmarks = landmarks_doc(flame_vertices_mm, mesh)
    nose = [np.array(landmarks["points"][name]["position"]) for name in ("nasion", "pronasale")]
    docs = {
        "landmarks.json": landmarks,
        "views.json": views_doc((nose[0] + nose[1]) / 2),
        "tools.json": tools_doc(vertex_count or mesh.n_vertices, tools),  # head.glb's own count
    }
    for name, doc in docs.items():
        (out_dir / name).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
