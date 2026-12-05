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
EXTRA_TOOLS = {
    "radix_height": ("Burun kökü", "Radix height", "mm", -3, 3, 0.1, "right90"),
    "nose_length": ("Burun uzunluğu", "Nose length", "mm", -5, 5, 0.1, "right90"),
    "columella_show": ("Delikler arası köprü", "Columella show", "mm", -3, 3, 0.1, "right90"),
    "alar_flare": ("Kanat açıklığı", "Alar flare", "mm", -2, 2, 0.1, "below"),
    "deviation_fix": ("Eğrilik düzeltme", "Deviation fix", "percent", 0, 100, 1, "front"),
    "supratip_break": ("Uç üstü çukurluğu", "Supratip break", "mm", -2, 2, 0.1, "right45"),
}
FACE_MIDLINE = ("glabella", "labrale_superius", "pogonion")  # with the eye corners' middle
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
    radix: tuple[float, float] = (3.0, 10.0)  # radix_height, around the nasion
    length_across: tuple[float, float] = (6.0, 14.0)  # nose_length: away from the dorsum and the tip
    length_along: float = 0.8  # share of the way nasion to tip from which the whole length change applies
    columella: tuple[float, float] = (2.0, 9.0)  # columella_show: a little of the tip, not the lip
    flare: tuple[float, float] = (3.0, 9.0)  # alar_flare: the alar lobules, the creases less
    nose: tuple[float, float] = (5.0, 7.0)  # deviation_fix: plateau and ramp, each grown by the lean
    lip_fade: float = 6.0  # deviation_fix: mm below the subnasale (and above the nasion) to fade out over
    eye_guard: tuple[float, float] = (6.0, 12.0)  # deviation_fix: nothing within 6 mm of an eye corner
    break_height: tuple[float, float] = (1.0, 4.5)  # supratip_break: up and down from the supratip
    break_across: tuple[float, float] = (3.0, 9.0)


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
    """The six core and six extra tools of ``tools.json`` for this head, with GLB indices of ``mesh``.

    ``vertices_mm`` (V, 3) are the head's vertices in the head frame (+X the person's left, +Y up, +Z
    forward) and ``faces`` (F, 3) index them. ``anchors`` maps the LANDMARKS names to vertex numbers; the
    default is the FLAME table.
    """
    cfg = settings or ToolSettings()
    v = np.asarray(vertices_mm, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    at = {name: int(i) for name, i in (anchors or {k: i for k, (i, _) in LANDMARKS.items()}).items()}
    graph = _graph(v, faces)
    reach = max(cfg.rotation[1], cfg.walls_across[1], cfg.length_across[1], cfg.nose[1], cfg.radix[1])

    def distance(*names: str | int, limit: float = reach) -> np.ndarray:
        ids = [at[n] if isinstance(n, str) else n for n in names]
        return dijkstra(graph, indices=ids, min_only=True, limit=limit)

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
    to_nose = dijkstra(graph, indices=[*ridge, at["pronasale"]], min_only=True, limit=reach)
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

    def along_all(direction) -> np.ndarray:
        return np.tile(np.asarray(direction, dtype=np.float64), (len(v), 1))

    # nose_length slides the nose along nasion -> tip, from nothing at the nasion to all of it near the tip.
    length = v[at["pronasale"]] - v[at["nasion"]]
    toward_tip = length / np.linalg.norm(length)
    share = np.clip((v - v[at["nasion"]]) @ toward_tip / np.linalg.norm(length) / cfg.length_along, 0, 1)
    # deviation_fix: each height's offset of the nose from the face's midline, removed at 100 percent.
    face_x = np.mean(
        [v[at[n], 0] for n in FACE_MIDLINE]
        + [(v[at["endocanthion_left"], 0] + v[at["endocanthion_right"], 0]) / 2]
    )
    lean = np.interp(v[:, 1], mid[order, 1], mid[order, 0]) - face_x
    most = np.abs(mid[:, 0] - face_x).max()
    nose_parts = (*ridge, "pronasale", "columella", "subnasale", "alar_left", "alar_right")
    inner, ramp = cfg.nose[0] + most, max(cfg.nose[1], 3 * most)
    # The nose only: fade out below the subnasale (the lip) and above the nasion; keep off the eye corners.
    nose_height = _falloff(y[at["subnasale"]] - y, 0, cfg.lip_fade) * _falloff(
        y - y[at["nasion"]], 0, cfg.lip_fade
    )
    corners = v[[at["endocanthion_left"], at["endocanthion_right"]]]
    off_eyes = 1 - _falloff(np.linalg.norm(v[:, None] - corners, axis=2).min(1), *cfg.eye_guard)
    into = vertex_normals(v, faces, np.arange(len(v)))[at["supratip"]]
    into = -into if into[2] >= 0 else into  # into the face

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
        "radix_height": (_falloff(distance("nasion"), *cfg.radix), {"vectors": along_all([0.0, 0.0, 1.0])}),
        "nose_length": (
            share * share * (3 - 2 * share) * _falloff(to_nose, *cfg.length_across),
            {"vectors": along_all(toward_tip)},
        ),
        "columella_show": (
            _falloff(distance("columella"), *cfg.columella),
            {"vectors": along_all([0, -1.0, 0])},
        ),
        "alar_flare": (
            _falloff(distance("alar_left", "alar_right"), *cfg.flare),
            {"vectors": sideways(cfg.alar_half_width)},
        ),
        "deviation_fix": (  # a bigger lean moves a wider zone, so the shift never folds the nose's flanks
            _falloff(distance(*nose_parts, limit=inner + ramp), inner, inner + ramp) * nose_height * off_eyes,
            {"vectors": np.stack([-lean / 100, np.zeros(len(v)), np.zeros(len(v))], 1)},
        ),
        "supratip_break": (
            _falloff(np.abs(y - y[at["supratip"]]), *cfg.break_height) * _falloff(across, *cfg.break_across),
            {"vectors": along_all(into)},
        ),
    }
    return [_tool(tool_id, weight, shape, mesh) for tool_id, (weight, shape) in regions.items()]


def _tool(tool_id: str, weight: np.ndarray, shape: dict, mesh: UVMesh) -> dict:
    core = tool_id in CORE_TOOLS
    tr, en, unit, low, high, step, view = CORE_TOOLS[tool_id] if core else EXTRA_TOOLS[tool_id]
    weight = np.round(np.where(np.isfinite(weight), weight, 0.0), DECIMALS)
    flame = np.flatnonzero(weight > 0)
    vectors = shape.get("vectors")
    glb, weights, moved = expand_to_copies(
        mesh, flame, weight[flame], None if vectors is None else np.round(vectors[flame], DECIMALS)
    )
    tool = {
        "id": tool_id,
        "label": {"tr": tr, "en": en},
        "level": "core" if core else "extra",
        "unit": unit,
        "min": low,
        "max": high,
        "step": step,
        "default": 0,
        "reference_view": view,
        "symmetric": tool_id != "deviation_fix",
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
