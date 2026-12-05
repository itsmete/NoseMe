"""build_tools on an invented nose (a height field, no faces) and on the FLAME mean head: each tool moves its
core by the slider value, both sides alike, smoothly, without folding the surface."""

import json
import re
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from noseme_ml.export import UVMesh
from noseme_ml.export.documents import tools_doc
from noseme_ml.tools import apply_tools
from noseme_ml.tools.build import CORE_TOOLS, EXTRA_TOOLS, FACE_MIDLINE, build_tools

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "shared" / "contracts" / "tools.schema.json"
STEP = 1.5  # mm between grid points


def nose_field(bend_mm: float = 0.0):
    """A face seen from the front with a nose on it: z = f(x, y), +Y up, +Z forward. ``bend_mm`` moves the
    nose's lower half sideways, like a deviated nose. Returns vertices, faces and the named points."""
    xs, ys = np.arange(-45, 45 + STEP / 2, STEP), np.arange(-55, 45 + STEP / 2, STEP)
    x, y = np.meshgrid(xs, ys)
    shift = bend_mm * np.clip((20 - y) / 40, 0, 1)
    u = x - shift
    height = np.interp(y, [-34, -20, 20, 40], [0, 22, 8, 0])  # subnasale, tip, nasion, forehead
    width = np.interp(y, [-34, -20, 20], [12, 11, 9])
    alae = sum(7 * np.exp(-(((u - s) ** 2 + (y + 27) ** 2) / 40)) for s in (-15, 15))
    z = 80 - 0.004 * x**2 + height * np.exp(-((u / width) ** 2)) + alae
    vertices = np.stack([x, y, z], -1).reshape(-1, 3)
    n, m = len(ys), len(xs)
    k = np.arange(n * m).reshape(n, m)
    a, b, c, d = (k[i : n - 1 + i, j : m - 1 + j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    left = np.arange(m - 1) < (m - 1) // 2  # diagonals mirrored across x = 0, so the mesh is symmetric
    quads = [np.where(left, q, r).ravel() for q, r in ((a, a), (b, b), (c, d), (b, a), (d, d), (c, c))]
    faces = np.r_[np.stack(quads[:3], 1), np.stack(quads[3:], 1)]  # counter-clockwise seen from +Z

    def at(px, py):
        return int(np.argmin(np.hypot(vertices[:, 0] - px, vertices[:, 1] - py)))

    def mid(py):
        return at(bend_mm * np.clip((20 - py) / 40, 0, 1), py)

    anchors = {name: mid(py) for name, py in [("nasion", 20), ("rhinion", -4), ("supratip", -16)]}
    anchors |= {name: mid(py) for name, py in [("pronasale", -20), ("columella", -27), ("subnasale", -34)]}
    side = bend_mm * 0.9
    anchors |= {"alar_left": at(side + 15, -27), "alar_right": at(side - 15, -27)}
    anchors |= {"alar_crease_left": at(side + 20, -30), "alar_crease_right": at(side - 20, -30)}
    anchors |= {"glabella": at(0, 38), "labrale_superius": at(0, -47), "pogonion": at(0, -55)}
    anchors |= {"endocanthion_left": at(17, 10), "endocanthion_right": at(-17, 10)}
    return vertices, faces, anchors


def built(bend_mm: float = 0.0):
    vertices, faces, anchors = nose_field(bend_mm)
    mesh = UVMesh(faces=faces, uv=np.zeros((len(vertices), 2)), source=np.arange(len(vertices)))
    return vertices, faces, anchors, {t["id"]: t for t in build_tools(vertices, faces, mesh, anchors)}


TOOLS = {**CORE_TOOLS, **EXTRA_TOOLS}


def moved_by(tool, base, anchors, value):
    """What the tool's contract value measures, after minus before (section 6 where it has a formula)."""
    out = apply_tools(base, [tool], {tool["id"]: value})
    tip, rh, na = anchors["pronasale"], anchors["rhinion"], anchors["nasion"]
    if tool["id"] == "radix_height":
        return out[na, 2] - base[na, 2]
    if tool["id"] == "nose_length":
        return np.linalg.norm(out[tip] - out[na]) - np.linalg.norm(base[tip] - base[na])
    if tool["id"] == "columella_show":
        return base[anchors["columella"], 1] - out[anchors["columella"], 1]
    if tool["id"] == "alar_flare":
        left, right = anchors["alar_left"], anchors["alar_right"]
        return np.linalg.norm(out[left] - out[right]) - np.linalg.norm(base[left] - base[right])
    if tool["id"] == "supratip_break":
        st = anchors["supratip"]
        return (out[st] - base[st]) @ tool["vectors"][tool["indices"].index(st)]
    if tool["id"] == "deviation_fix":  # the share of the tip's offset from the face midline that is gone
        corners = [anchors["endocanthion_left"], anchors["endocanthion_right"]]
        face_x = np.mean([base[anchors[n], 0] for n in FACE_MIDLINE] + [base[corners, 0].mean()])
        before, after = base[tip, 0] - face_x, out[tip, 0] - face_x
        if abs(before) < 0.05:  # a straight nose: nothing to fix, so nothing moves
            assert np.abs(out - base).max() < 0.01
            return value
        return 100 * (1 - after / before)
    if tool["id"] == "dorsal_hump":
        return (out[rh] - base[rh]) @ tool["vectors"][tool["indices"].index(rh)]
    if tool["id"] == "tip_projection":
        return out[tip, 2] - base[tip, 2]
    if tool["id"] == "tip_rotation":
        a, b = base[tip] - tool["pivot"], out[tip] - tool["pivot"]
        return np.degrees(np.arctan2(b[1], b[2]) - np.arctan2(a[1], a[2]))
    if tool["id"] == "alar_base_width":
        left, right = anchors["alar_crease_left"], anchors["alar_crease_right"]
    else:  # the vertices nearest to the core that take 98 % of half the value, either side, within 12 mm
        core = tip if tool["id"] == "tip_width" else rh
        idx, w = np.array(tool["indices"]), np.array(tool["weights"])
        share = np.array(tool["vectors"])[:, 0]
        near = np.linalg.norm(base[idx] - base[core], axis=1)
        full = [np.where(w * side * share > 0.49, near, np.inf) for side in (1, -1)]
        assert min(f.min() for f in full) < 12
        left, right = (idx[np.argmin(f)] for f in full)
    return (out[left, 0] - out[right, 0]) - (base[left, 0] - base[right, 0])


def flipped(base, out, faces):
    def normal(p):
        return np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])

    return int(((normal(base) * normal(out)).sum(1) <= 0).sum())


def test_the_twelve_tools_match_the_contract_schema_and_table():
    vertices, _, _, tools = built()
    doc = tools_doc(len(vertices), list(tools.values()))
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text("utf-8"))).validate(doc)
    assert list(tools) == list(TOOLS)
    for tool_id, (tr, _, unit, low, high, _, view) in TOOLS.items():
        tool = tools[tool_id]
        assert (tool["label"]["tr"], tool["unit"], tool["min"], tool["max"]) == (tr, unit, low, high)
        level = "core" if tool_id in CORE_TOOLS else "extra"
        assert tool["reference_view"] == view and tool["level"] == level and max(tool["weights"]) == 1


def test_the_table_in_code_is_the_rows_of_the_contract_section_5():
    doc = (ROOT / "docs" / "ML_INTERFACE.md").read_text("utf-8")
    rows = re.findall(
        r"^\| `(\w+)` \| ([^|]+) \| (\w+) \| ([^|]+) \|[^|]+\| `(\w+)` \| (?:core|extra) \|$", doc, re.M
    )
    table = {}
    for tool_id, tr, unit, span, view in rows:
        both = span.startswith("±")
        low, high = (-float(span[1:]), float(span[1:])) if both else map(float, span.split(" / "))
        table[tool_id] = (tr.strip(), unit, low, high, view)
    code = {k: (tr, unit, low, high, view) for k, (tr, _, unit, low, high, _, view) in TOOLS.items()}
    assert table == code


def test_a_positive_value_moves_the_way_the_contract_says():
    vertices, _, anchors, tools = built()
    tip, rh = anchors["pronasale"], anchors["rhinion"]

    def moved(tool_id):
        return apply_tools(vertices, [tools[tool_id]], {tool_id: 1.0}) - vertices

    assert moved("dorsal_hump")[rh, 2] > 0.5  # the dorsum comes out of the face
    assert moved("tip_projection")[tip, 2] == pytest.approx(1.0)  # forward
    assert moved("tip_rotation")[tip, 1] > 0  # the tip turns up
    for tool_id in ("tip_width", "alar_base_width", "dorsum_width", "alar_flare"):
        assert moved_by(tools[tool_id], vertices, anchors, 1.0) > 0.95  # wider
    assert moved("radix_height")[anchors["nasion"], 2] == pytest.approx(1.0)  # forward
    assert moved_by(tools["nose_length"], vertices, anchors, 1.0) > 0.95  # longer
    assert moved("columella_show")[anchors["columella"], 1] == pytest.approx(-1.0)  # down
    assert moved("supratip_break")[anchors["supratip"], 2] < -0.3  # a deeper dip: into the face


@pytest.mark.parametrize("bend_mm", [0.0, 4.0])
def test_all_six_at_once_at_their_min_or_at_their_max_fold_nothing(bend_mm):
    vertices, faces, _, tools = built(bend_mm)
    for end in ("min", "max"):
        out = apply_tools(vertices, list(tools.values()), {k: t[end] for k, t in tools.items()})
        assert flipped(vertices, out, faces) == 0


@pytest.mark.parametrize("bend_mm", [0.0, 4.0])
@pytest.mark.parametrize("tool_id", list(TOOLS))
def test_each_tool_moves_its_core_by_the_value_at_both_ends_without_folding(tool_id, bend_mm):
    vertices, faces, anchors, tools = built(bend_mm)
    tool = tools[tool_id]
    for value in (tool["min"], tool["max"]):
        assert moved_by(tool, vertices, anchors, value) == pytest.approx(value, rel=0.05)
        assert flipped(vertices, apply_tools(vertices, [tool], {tool_id: value}), faces) == 0


@pytest.mark.parametrize("tool_id", list(TOOLS))
def test_left_and_right_move_alike_and_the_weights_have_no_step(tool_id):
    vertices, faces, _, tools = built()
    tool = tools[tool_id]
    delta = apply_tools(vertices, [tool], {tool_id: tool["max"]}) - vertices
    mirror = np.argmin(np.linalg.norm(vertices[:, None, :2] * [-1, 1] - vertices[None, :, :2], axis=2), 1)
    assert np.abs(delta[mirror] * [-1, 1, 1] - delta).max() < 1e-6
    weight = np.zeros(len(vertices))
    weight[tool["indices"]] = tool["weights"]
    edges = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    assert (np.abs(weight[edges[:, 0]] - weight[edges[:, 1]]) / length).max() < 0.4  # per mm: no step


def test_deviation_fix_puts_a_bent_nose_on_the_face_midline_at_100_percent():
    vertices, faces, anchors, tools = built(bend_mm=4.0)
    assert moved_by(tools["deviation_fix"], vertices, anchors, 100) == pytest.approx(100, abs=2)
    assert moved_by(tools["deviation_fix"], vertices, anchors, 50) == pytest.approx(50, abs=1)


@pytest.mark.parametrize("bend_mm", [4.5, 6.0])
def test_deviation_fix_straightens_the_nose_base_and_leaves_the_lip_and_eyes(bend_mm):
    vertices, faces, anchors, tools = built(bend_mm)
    out = apply_tools(vertices, [tools["deviation_fix"]], {"deviation_fix": 100})
    corners = [anchors["endocanthion_left"], anchors["endocanthion_right"]]
    face_x = np.mean([vertices[anchors[n], 0] for n in FACE_MIDLINE] + [vertices[corners, 0].mean()])
    for name in ("pronasale", "columella", "subnasale"):  # the tip and the base both come onto the midline
        before, after = vertices[anchors[name], 0] - face_x, out[anchors[name], 0] - face_x
        assert abs(after) < 0.05 * abs(before), name
    moved = np.linalg.norm(out - vertices, axis=1)
    lip = vertices[:, 1] < vertices[anchors["subnasale"], 1] - 8  # the upper lip, 8 mm under the nose
    assert moved[lip].max() < 0.01
    assert moved[corners].max() < 0.01
    assert flipped(vertices, out, faces) == 0


def test_a_bent_nose_keeps_its_own_midline_still_under_the_width_tools():
    vertices, _, anchors, tools = built(bend_mm=4.0)
    for tool_id in ("tip_width", "dorsum_width"):
        tool = tools[tool_id]
        out = apply_tools(vertices, [tool], {tool_id: tool["min"]})
        for name in ("pronasale", "supratip", "rhinion"):
            assert abs(out[anchors[name], 0] - vertices[anchors[name], 0]) < 0.05


@pytest.mark.assets
def test_on_the_flame_mean_head_the_tools_hit_their_values_and_stay_on_the_nose():
    from noseme_ml.doctor import assets_dir

    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    from scipy.spatial import cKDTree

    from noseme_ml.export import load_uv_mesh
    from noseme_ml.export.vertices import LANDMARKS
    from noseme_ml.fit import Fitter
    from noseme_ml.flame import load_default

    _, masks = load_default("cpu")
    masks = {k: np.asarray(v, dtype=bool) for k, v in masks.items()}
    head, mesh = np.asarray(Fitter.load().mean_head()), load_uv_mesh()
    base = mesh.split(head)
    first = mesh.first_copy(len(head))
    anchors = {name: int(first[i]) for name, (i, _) in LANDMARKS.items()}
    keep = np.flatnonzero(masks["left_eyeball"] | masks["right_eyeball"] | masks["lips"])
    corners = head[[LANDMARKS["endocanthion_left"][0], LANDMARKS["endocanthion_right"][0]]]
    nose = cKDTree(head[masks["nose"]])
    tools = build_tools(head, mesh.flame_faces, mesh)
    for tool in tools:
        flame = mesh.source[tool["indices"]]
        assert not np.isin(flame, keep).any()
        assert np.linalg.norm(head[flame][:, None] - corners, axis=2).min() > 10  # eye corners: 10 mm off
        margin = 15 if tool["level"] == "core" else 20  # the radix sits above FLAME's nose mask
        assert nose.query(head[flame])[0].max() < margin  # not onto the cheeks
        assert np.isin(mesh.source, flame).sum() == len(tool["indices"])  # every seam copy is listed
        for value in (tool["min"], tool["max"]):
            assert moved_by(tool, base, anchors, value) == pytest.approx(value, rel=0.05)
            assert flipped(base, apply_tools(base, [tool], {tool["id"]: value}), mesh.faces) == 0
    for end in ("min", "max"):
        out = apply_tools(base, tools, {tool["id"]: tool[end] for tool in tools})
        assert flipped(base, out, mesh.faces) == 0
