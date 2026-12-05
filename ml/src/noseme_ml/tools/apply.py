"""Apply the nose tools to a mesh: the Python reference of docs/ML_INTERFACE.md section 4.

Every delta is computed from the base positions and the deltas are summed, so the tool order does not
matter. The web editor (``web/src/tools.ts``) and the preview page (``mock/apply_tools.mjs``) must give the
same positions within 0.01 mm: ``shared/contracts/fixtures/tools_golden_*.json`` holds the numbers.

Light to import (numpy only). Positions are (N, 3) arrays in millimeters; angles are in degrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

# Vertices in one 0.01 mm cell are one point: the grid of weldGroups in mock/apply_tools.mjs.
WELD_CELLS_PER_MM = 100


def rotate(points: np.ndarray, axis: Sequence[float], degrees: float | np.ndarray) -> np.ndarray:
    """Rodrigues rotation of the rows of ``points`` about ``axis`` (any length) through the origin.

    ``degrees`` is one angle or one per row. Right-handed: +90 about +z takes +x to +y.
    """
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    t = np.radians(np.atleast_1d(np.asarray(degrees, dtype=np.float64)))[:, None]
    p = np.asarray(points, dtype=np.float64)
    return p * np.cos(t) + np.cross(k, p) * np.sin(t) + k * (p @ k)[:, None] * (1 - np.cos(t))


def apply_tools(base_mm: np.ndarray, tools: Sequence[Mapping], values: Mapping[str, float]) -> np.ndarray:
    """``p_final = p + sum over tools of delta_t(p, value_t)``, as a new (N, 3) array; ``base_mm`` is kept.

    ``tools`` is the ``tools`` list of ``tools.json``, ``values`` maps a tool id to the slider value in the
    tool's unit. A missing value or a 0 changes nothing, and so does a vertex that is not in ``indices``.
    Values are not clamped to ``min`` and ``max``: the editor keeps them in range.
    """
    base = np.asarray(base_mm, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 3:
        raise ValueError(f"base_mm must have shape (N, 3), got {base.shape}")
    out = base.copy()
    for tool in tools:
        value = float(values.get(tool["id"], 0.0))
        if not np.isfinite(value):
            raise ValueError(f"{tool['id']}: the value is {value}")
        if value == 0.0:
            continue
        idx = np.asarray(tool["indices"], dtype=np.int64)
        weight = np.asarray(tool["weights"], dtype=np.float64)
        if len(idx) != len(weight) or (len(idx) and (idx.min() < 0 or idx.max() >= len(base))):
            raise ValueError(f"{tool['id']}: indices and weights do not fit a mesh of {len(base)} vertices")
        if tool["kind"] == "displace":
            delta = value * weight[:, None] * np.asarray(tool["vectors"], dtype=np.float64)
        else:
            q = base[idx] - np.asarray(tool["pivot"], dtype=np.float64)
            delta = rotate(q, tool["axis"], value * weight) - q
        np.add.at(out, idx, delta)  # an index listed twice adds twice, like the JavaScript
    return out


def weld_groups(positions_mm: np.ndarray) -> np.ndarray:
    """(N,) group id per vertex; copies at the same position (UV seams) share an id."""
    cells = np.floor(np.asarray(positions_mm, dtype=np.float64) * WELD_CELLS_PER_MM + 0.5)  # Math.round
    return np.unique(cells, axis=0, return_inverse=True)[1].reshape(-1)


def vertex_normals(
    positions_mm: np.ndarray, faces: np.ndarray, groups: np.ndarray | None = None
) -> np.ndarray:
    """(N, 3) unit normals, area weighted and summed over each weld group, so seams do not show.

    ``faces`` holds vertex indices, counter-clockwise seen from outside, flat or as (F, 3).
    ``groups`` defaults to ``weld_groups(positions_mm)``; the base mesh groups serve every slider value.
    """
    p = np.asarray(positions_mm, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    groups = weld_groups(p) if groups is None else np.asarray(groups)
    face_normal = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])  # length is twice the area
    total = np.zeros((groups.max() + 1, 3))
    for corner in f.T:
        np.add.at(total, groups[corner], face_normal)
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return (total / np.where(length == 0, 1.0, length))[groups]
