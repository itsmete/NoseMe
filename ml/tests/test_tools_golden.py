"""The golden fixtures of the tool maths: shared/contracts/fixtures/tools_golden_*.json.

The web editor locks to them at 0.01 mm. Each file holds an invented mesh with a UV seam, a tools.json and
slider cases with the expected positions and normals. The numbers come from ``oracle_positions`` below
(quaternions on plain lists, no numpy and no code from ``noseme_ml.tools``) and from the hand-worked ``HAND``
table. ``test_tools_apply.py`` checks that ``apply_tools`` reproduces them.
The keys are the file names: ``displace``, ``rotate`` and ``overlap``.
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import jsonschema
import numpy as np
import pytest

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
PATHS = {
    p.stem.removeprefix("tools_golden_"): p for p in (CONTRACTS / "fixtures").glob("tools_golden_*.json")
}
FIXTURES = {name: json.loads(path.read_text("utf-8")) for name, path in PATHS.items()}
CASES = [(name, case) for name, fx in sorted(FIXTURES.items()) for case in fx["cases"]]
CASE_IDS = [f"{name}: {case['name']}" for name, case in CASES]
RUNNER = Path(__file__).with_name("run_golden.mjs")
C15, S15 = (math.sqrt(6) + math.sqrt(2)) / 4, (math.sqrt(6) - math.sqrt(2)) / 4  # cos and sin of 15 degrees


# The independent calculation: quaternions instead of Rodrigues, a dict instead of a sort.
def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def weld_key(p):
    return tuple(math.floor(c * 100 + 0.5) for c in p)  # the 0.01 mm grid of the web's weldGroups


def quaternion_turn(v, axis, degrees):
    """v turned by the unit quaternion (w, u): v + 2w (u x v) + 2 u x (u x v)."""
    n = math.sqrt(sum(a * a for a in axis))
    half = math.radians(degrees) / 2
    w, u = math.cos(half), [math.sin(half) * a / n for a in axis]
    uv = cross(u, v)
    return [v[i] + 2 * w * uv[i] + 2 * cross(u, uv)[i] for i in range(3)]


def oracle_positions(base, tools, values):
    out = [list(p) for p in base]
    for tool in tools:
        value = values.get(tool["id"], 0)
        for j, i in enumerate(tool["indices"]):
            w = tool["weights"][j]
            if tool["kind"] == "displace":
                delta = [value * w * c for c in tool["vectors"][j]]
            else:
                q = [base[i][c] - tool["pivot"][c] for c in range(3)]
                turned = quaternion_turn(q, tool["axis"], value * w)
                delta = [turned[c] - q[c] for c in range(3)]
            out[i] = [out[i][c] + delta[c] for c in range(3)]
    return out


def oracle_normals(pos, faces):
    total = {}
    for f in range(0, len(faces), 3):
        a, b, c = faces[f : f + 3]
        n = cross([pos[b][i] - pos[a][i] for i in range(3)], [pos[c][i] - pos[a][i] for i in range(3)])
        for v in (a, b, c):
            old = total.get(weld_key(pos[v]), [0, 0, 0])
            total[weld_key(pos[v])] = [old[i] + n[i] for i in range(3)]
    return [[x / (math.hypot(*total[weld_key(p)]) or 1) for x in total[weld_key(p)]] for p in pos]


# Hand-worked: (fixture, slider values, vertex, position). Weights, vectors and bases are in the files.
HAND = [
    # dorsal_hump: vertex 14 (0,10,108), weight 1, vector (0,.5,1): -4 * (0,.5,1) = (0,-2,-4). Copy 15 too.
    ("displace", {"dorsal_hump": -4}, 14, (0, 8, 104)),
    ("displace", {"dorsal_hump": -4}, 15, (0, 8, 104)),
    # vertex 16 (3,10,106): weight .5, vector (.25,.5,1): -4 * .5 * (.25,.5,1) = (-.5,-1,-2)
    ("displace", {"dorsal_hump": -4}, 16, (2.5, 9, 104)),
    # vertex 13 (-3,10,106): weight .5, vector (-.25,.5,1): 2 * .5 * (-.25,.5,1) = (-.25,.5,1)
    ("displace", {"dorsal_hump": 2}, 13, (-3.25, 10.5, 107)),
    # dorsum_width: vertices 13, 16 (x = -3, 3), weight 1, vectors (-.5,0,0), (.5,0,0): width 6 grows by 2.
    ("displace", {"dorsum_width": 2}, 13, (-4, 10, 106)),
    ("displace", {"dorsum_width": 2}, 16, (4, 10, 106)),
    ("displace", {"dorsum_width": -2}, 16, (2, 10, 106)),
    # vertex 17 (6,10,100): weight .5: 2 * .5 * .5 = 0.5
    ("displace", {"dorsum_width": 2}, 17, (6.5, 10, 100)),
    # vertex 16 in both tools: 1.5 * .5 * (.25,.5,1) = (.1875,.375,.75), plus -1 * 1 * (.5,0,0)
    ("displace", {"dorsal_hump": 1.5, "dorsum_width": -1}, 16, (2.6875, 10.375, 106.75)),
    # vertex 16 again: (-.5,-1,-2) from the hump at -4, plus (1,0,0) from the width at 2
    ("displace", {"dorsal_hump": -4, "dorsum_width": 2}, 16, (3.5, 9, 104)),
    # an explicit 0 moves nothing: vertex 14 stays, vertex 16 gets only 1 * 1 * .5 from the width
    ("displace", {"dorsal_hump": 0, "dorsum_width": 1}, 14, (0, 10, 108)),
    ("displace", {"dorsal_hump": 0, "dorsum_width": 1}, 16, (3.5, 10, 106)),
    # tip_rotation: vertex 26 (0,20,100), weight 1, pivot (0,10,100), axis +x: the offset (y,z) = (10,0) turns
    # to (10 cos a, 10 sin a). The seam copy 27 turns the same.
    ("rotate", {"tip_rotation": 15}, 26, (0, 10 + 10 * C15, 100 + 10 * S15)),
    ("rotate", {"tip_rotation": 15}, 27, (0, 10 + 10 * C15, 100 + 10 * S15)),
    ("rotate", {"tip_rotation": -15}, 26, (0, 10 + 10 * C15, 100 - 10 * S15)),
    # vertex 14 (0,10,108) is only in tip_projection, weight .2, vector (0,0,1): z moves by 4 * .2
    ("overlap", {"tip_projection": 4, "tip_rotation": -15}, 14, (0, 10, 108.8)),
]


def case_with(name, values):
    return next(c for c in FIXTURES[name]["cases"] if c["values"] == values)


def positions_of(case):
    return np.reshape(case["expected_positions_mm"], (-1, 3))


def mesh(name):
    return np.reshape(FIXTURES[name]["base_positions_mm"], (-1, 3)), FIXTURES[name]["tools_json"]["tools"]


def seam_pairs(base):
    where = {}
    for i, p in enumerate(base):
        where.setdefault(weld_key(p), []).append(i)
    return [v for v in where.values() if len(v) > 1]


def test_the_three_fixtures_are_there():
    assert sorted(FIXTURES) == ["displace", "overlap", "rotate"]


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_tools_json_inside_matches_the_schema_and_the_arrays_fit_the_mesh(name):
    schema = json.loads((CONTRACTS / "tools.schema.json").read_text("utf-8"))
    fx = FIXTURES[name]
    jsonschema.Draft202012Validator(schema).validate(fx["tools_json"])
    base, tools = mesh(name)
    assert fx["tools_json"]["mesh"]["vertex_count"] == len(base) and max(fx["faces"]) < len(base)
    assert all(max(t["indices"]) < len(base) for t in tools) and len({t["id"] for t in tools}) == len(tools)
    for case in fx["cases"]:
        assert len(case["expected_positions_mm"]) == len(case["expected_normals"]) == 3 * len(base)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_mesh_has_seam_pairs_and_every_tool_treats_both_copies_alike(name):
    base, tools = mesh(name)
    pairs = seam_pairs(base)
    assert len(pairs) >= 1 and all(len(p) == 2 for p in pairs)
    for tool in tools:
        where = {i: j for j, i in enumerate(tool["indices"])}
        for a, b in pairs:
            assert (a in where) == (b in where)
            keys = ("weights", "vectors") if tool["kind"] == "displace" else ("weights",)
            assert a not in where or all(tool[k][where[a]] == tool[k][where[b]] for k in keys)


@pytest.mark.parametrize(("name", "case"), CASES, ids=CASE_IDS)
def test_the_stored_numbers_equal_the_independent_calculation_to_1e_6(name, case):
    base, tools = mesh(name)
    pos = oracle_positions(base.tolist(), tools, case["values"])
    np.testing.assert_allclose(np.ravel(pos), case["expected_positions_mm"], atol=1e-6, rtol=0)
    reversed_pos = oracle_positions(base.tolist(), tools[::-1], case["values"])  # the order is free
    np.testing.assert_allclose(np.ravel(reversed_pos), np.ravel(pos), atol=1e-12, rtol=0)
    normals = oracle_normals(pos, FIXTURES[name]["faces"])
    np.testing.assert_allclose(np.ravel(normals), case["expected_normals"], atol=1e-6, rtol=0)


@pytest.mark.parametrize(("name", "case"), CASES, ids=CASE_IDS)
def test_seam_copies_end_at_one_position_and_unlisted_vertices_stay(name, case):
    base, tools = mesh(name)
    out = positions_of(case)
    for pair in seam_pairs(base):
        assert np.abs(out[pair[0]] - out[pair[1]]).max() < 1e-6
    unlisted = np.setdiff1d(np.arange(len(base)), np.concatenate([t["indices"] for t in tools]))
    np.testing.assert_array_equal(out[unlisted], base[unlisted])


@pytest.mark.parametrize(("name", "values", "vertex", "position"), HAND, ids=lambda x: str(x)[:30])
def test_hand_worked_positions(name, values, vertex, position):
    np.testing.assert_allclose(positions_of(case_with(name, values))[vertex], position, atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_every_tool_is_tried_at_both_ends_of_its_range(name):
    for tool in FIXTURES[name]["tools_json"]["tools"]:
        tried = {c["values"][tool["id"]] for c in FIXTURES[name]["cases"] if tool["id"] in c["values"]}
        assert {tool["min"], tool["max"]} <= tried, tool["id"]


@pytest.mark.parametrize(("name", "value"), [("rotate", 15), ("overlap", 10)])
def test_a_rotation_keeps_the_distance_to_the_pivot_and_the_part_along_the_axis(name, value):
    base, tools = mesh(name)
    tool = next(t for t in tools if t["kind"] == "rotate")
    moved = positions_of(case_with(name, {"tip_rotation": value}))
    idx, pivot, axis = tool["indices"], np.array(tool["pivot"]), np.array(tool["axis"], dtype=float)
    distances = [np.linalg.norm(p[idx] - pivot, axis=1) for p in (moved, base)]
    np.testing.assert_allclose(distances[0], distances[1], atol=1e-6)
    np.testing.assert_allclose((moved[idx] - base[idx]) @ axis, 0, atol=1e-5)
    assert np.abs(moved[idx] - base[idx]).max() > 0.5  # it did turn


def test_overlapping_tools_add_their_deltas_from_the_base_and_one_after_the_other_would_differ():
    base, tools = mesh("overlap")
    projection, rotation, both = (
        positions_of(case_with("overlap", v))
        for v in ({"tip_projection": 2}, {"tip_rotation": 10}, {"tip_projection": 2, "tip_rotation": 10})
    )
    np.testing.assert_allclose(both - base, (projection - base) + (rotation - base), atol=2e-6)
    rotation_tool = [t for t in tools if t["id"] == "tip_rotation"]
    turned_after = oracle_positions(projection.tolist(), rotation_tool, {"tip_rotation": 10})
    assert np.abs(np.array(turned_after) - both).max() > 0.01


@pytest.mark.parametrize("impl", ["mock", "web"])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_javascript_implementations_agree_within_0_01_mm(name, impl):
    """``mock/apply_tools.mjs`` and ``web/src/tools.ts`` (run by node's type stripping, no install)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    command = [node, str(RUNNER), str(PATHS[name]), impl]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if done.returncode == 77:
        pytest.skip("this node cannot run a .ts file (type stripping needs node 22.18 or newer)")
    assert done.returncode == 0, done.stderr
    for case, got in zip(FIXTURES[name]["cases"], json.loads(done.stdout), strict=True):
        label = case["name"]
        np.testing.assert_allclose(
            got["positions"], case["expected_positions_mm"], atol=0.01, rtol=0, err_msg=label
        )
        np.testing.assert_allclose(got["normals"], case["expected_normals"], atol=1e-5, rtol=0, err_msg=label)
