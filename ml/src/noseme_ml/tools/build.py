"""The nose tools of one head (docs/ML_INTERFACE.md sections 4 and 5): where each tool acts and how far.

Each region is found on the head as exported (the fit after the nose stage and the hair), so it follows
this person's nose, not the mean head. A region is anchored at the named vertices of
``export.vertices.LANDMARKS``; its weight is 1 at the core and falls to 0 with the distance along the
surface (smoothstep), so there is no step at its edge. At the core a slider value v moves the surface by
v mm, or turns it by v degrees. A width tool moves each side by half the value and the midline not at all,
so the measured width changes by v.

Numpy and scipy only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from noseme_ml.export.vertices import LANDMARKS, expand_to_copies
from noseme_ml.tools.apply import vertex_normals

if TYPE_CHECKING:
    from noseme_ml.export.mesh import UVMesh

# id: Turkish label, English label, unit, min, max, step, reference view (contract section 5)
CORE_TOOLS = {
    "dorsal_hump": ("Burun sırtı kemeri", "Dorsal hump", "mm", -4, 2, 0.1, "right90"),
    "tip_projection": ("Burun ucu çıkıklığı", "Tip projection", "mm", -4, 4, 0.1, "right90"),
    "tip_rotation": ("Burun ucu kalkıklığı", "Tip rotation", "deg", -15, 15, 0.5, "right90"),
    "tip_width": ("Burun ucu genişliği", "Tip width", "mm", -3, 1, 0.1, "front"),
    "alar_base_width": ("Kanat tabanı genişliği", "Alar base width", "mm", -4, 2, 0.1, "below"),
    "dorsum_width": ("Burun sırtı genişliği", "Dorsum width", "mm", -2, 2, 0.1, "front"),
}
MIDLINE = ("nasion", "rhinion", "supratip", "pronasale", "columella", "subnasale")
DECIMALS = 4  # weights and vectors in tools.json: 0.1 micrometer at a 1 mm slider value


@dataclass(frozen=True)
class ToolSettings:
    """Region sizes in mm along the surface: weight 1 out to the first number, 0 from the second on."""

    tip: tuple[float, float] = (3.0, 14.0)  # tip_projection, around the pronasale
    rotation: tuple[float, float] = (5.0, 22.0)  # tip_rotation: the lower nose turns along, not the lip
    tip_width: tuple[float, float] = (7.0, 15.0)  # weight 1 over the domes
    alar: tuple[float, float] = (4.0, 13.0)  # around the alae and their creases
    hump_across: tuple[float, float] = (2.0, 10.0)  # away from the dorsum's ridge line
    walls_across: tuple[float, float] = (7.0, 14.0)  # dorsum_width: the side walls, not the cheeks
    hump_along: float = 0.15  # share of the way rhinion to nasion (or to supratip) at full weight
    walls_along: float = 0.35
    tip_half_width: float = 3.5  # mm off the midline where a width tool reaches its full half value
    alar_half_width: float = 8.0
    walls_half_width: float = 4.0


def _falloff(distance: np.ndarray, inner: float, outer: float) -> np.ndarray:
    t = np.clip((distance - inner) / (outer - inner), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _sides(offset_mm: np.ndarray, half_width: float) -> np.ndarray:
    """-1 to 1 across the midline, smooth and 0 on it: each side's share of a width change, signed."""
    t = np.clip(np.abs(offset_mm) / half_width, 0.0, 1.0)
    return np.sign(offset_mm) * t * t * (3.0 - 2.0 * t)


def _graph(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    """The mesh's edges weighted by length (mm). Each edge once: two faces share it, and a sparse matrix
    sums repeated entries, which would double every inner edge."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    lengths = np.maximum(np.linalg.norm(vertices[rows] - vertices[cols], axis=1), 1e-9)  # 0 reads as no edge
    return sparse.csr_matrix((lengths, (rows, cols)), shape=(len(vertices),) * 2)


def _along(y: np.ndarray, core: float, up: float, down: float) -> np.ndarray:
    """Share of the way from the core height to the end height above or below it (0 at the core)."""
    above = (y - core) / max(up - core, 1.0)
    below = (core - y) / max(core - down, 1.0)
    return np.where(y >= core, above, below)


def build_tools(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    mesh: UVMesh,
    anchors: Mapping[str, int] | None = None,
    settings: ToolSettings | None = None,
) -> list[dict]:
    """The six core tools of ``tools.json`` for this head, with GLB indices of ``mesh``.

    ``vertices_mm`` (V, 3) are the head's vertices in the head frame (+X the person's left, +Y up, +Z
    forward) and ``faces`` (F, 3) index them. ``anchors`` maps the LANDMARKS names to vertex numbers; the
    default is the FLAME table.
    """
    cfg = settings or ToolSettings()
    v = np.asarray(vertices_mm, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    at = {name: int(i) for name, i in (anchors or {k: i for k, (i, _) in LANDMARKS.items()}).items()}
    graph = _graph(v, faces)
    reach = max(cfg.tip[1], cfg.rotation[1], cfg.tip_width[1], cfg.alar[1], cfg.walls_across[1])

    def distance(*names: str, limit: float = reach) -> np.ndarray:
        return dijkstra(graph, indices=[at[n] for n in names], min_only=True, limit=limit)

    # The nose's own midline, height by height: a bent nose keeps its bend.
    mid = np.array([v[at[n]] for n in MIDLINE])
    order = np.argsort(mid[:, 1])
    offset = v[:, 0] - np.interp(v[:, 1], mid[order, 1], mid[order, 0])

    # The dorsum's ridge: the shortest surface path from nasion to supratip; its height runs from 0 at the
    # rhinion to 1 at either end.
    _, previous = dijkstra(graph, indices=at["nasion"], return_predecessors=True)
    ridge, node = [], at["supratip"]
    while node >= 0 and len(ridge) < len(v):
        ridge.append(node)
        node = previous[node]
    across = dijkstra(graph, indices=ridge, min_only=True, limit=reach)
    y = v[:, 1]
    along = _along(y, y[at["rhinion"]], y[at["nasion"]], y[at["supratip"]])
    # The dorsum moves as one along its normal at the rhinion: per-vertex normals would fold a sharp ridge.
    dorsum = vertex_normals(v, faces, np.arange(len(v)))[at["rhinion"]]
    dorsum = dorsum if dorsum[2] >= 0 else -dorsum  # out of the face: +Z
    to_tip = distance("pronasale")
    creases = (v[at["alar_crease_left"]] + v[at["alar_crease_right"]]) / 2
    pivot = np.array([v[at["subnasale"], 0], creases[1], creases[2]])

    def sideways(half_width: float) -> np.ndarray:
        return np.stack([0.5 * _sides(offset, half_width), np.zeros(len(v)), np.zeros(len(v))], 1)

    regions = {
        "dorsal_hump": (
            _falloff(along, cfg.hump_along, 1.0) * _falloff(across, *cfg.hump_across),
            {"vectors": np.tile(dorsum, (len(v), 1))},
        ),
        "tip_projection": (_falloff(to_tip, *cfg.tip), {"vectors": np.tile([0.0, 0.0, 1.0], (len(v), 1))}),
        "tip_rotation": (_falloff(to_tip, *cfg.rotation), {"pivot": pivot, "axis": [-1.0, 0.0, 0.0]}),
        "tip_width": (_falloff(to_tip, *cfg.tip_width), {"vectors": sideways(cfg.tip_half_width)}),
        "alar_base_width": (
            _falloff(distance("alar_left", "alar_crease_left", "alar_right", "alar_crease_right"), *cfg.alar),
            {"vectors": sideways(cfg.alar_half_width)},
        ),
        "dorsum_width": (
            _falloff(along, cfg.walls_along, 1.0) * _falloff(across, *cfg.walls_across),
            {"vectors": sideways(cfg.walls_half_width)},
        ),
    }
    return [_tool(tool_id, weight, shape, mesh) for tool_id, (weight, shape) in regions.items()]


def _tool(tool_id: str, weight: np.ndarray, shape: dict, mesh: UVMesh) -> dict:
    tr, en, unit, low, high, step, view = CORE_TOOLS[tool_id]
    weight = np.round(np.where(np.isfinite(weight), weight, 0.0), DECIMALS)
    flame = np.flatnonzero(weight > 0)
    vectors = shape.get("vectors")
    glb, weights, moved = expand_to_copies(
        mesh, flame, weight[flame], None if vectors is None else np.round(vectors[flame], DECIMALS)
    )
    tool = {
        "id": tool_id,
        "label": {"tr": tr, "en": en},
        "level": "core",
        "unit": unit,
        "min": low,
        "max": high,
        "step": step,
        "default": 0,
        "reference_view": view,
        "symmetric": True,
        "kind": "displace" if vectors is not None else "rotate",
        "indices": glb.tolist(),
        "weights": weights.tolist(),
    }
    if vectors is not None:
        tool["vectors"] = moved.tolist()
    else:
        tool["pivot"] = [round(float(c), 3) for c in shape["pivot"]]
        tool["axis"] = [float(c) for c in shape["axis"]]
    return tool
