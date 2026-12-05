"""The tool maths of docs/ML_INTERFACE.md section 4. Expected numbers are worked out by hand in comments."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from noseme_ml.tools import apply_tools, rotate, vertex_normals, weld_groups

ROOT_SQRT = 2**0.5
GOLDEN = sorted(
    (Path(__file__).resolve().parents[2] / "shared/contracts/fixtures").glob("tools_golden_*.json")
)


def move(vectors, weights, indices, tool_id="tip_width"):
    return {"id": tool_id, "kind": "displace", "indices": indices, "weights": weights, "vectors": vectors}


def turn(axis, pivot, weights, indices, tool_id="tip_rotation"):
    tool = {"id": tool_id, "kind": "rotate", "indices": indices, "weights": weights}
    return tool | {"axis": axis, "pivot": pivot}


def spin(point, tool, value):
    return apply_tools([point], [tool], {tool["id"]: value})[0]


def test_displace_moves_each_vertex_by_value_times_weight_times_vector():
    # value 2: weights 0.4, 1.0 and 0.6 give +0.8, +2 and +1.2 in z.
    base = np.array([[0, 26, 112], [0, 22, 116], [0, 14, 110.0]])
    out = apply_tools(base, [move([[0, 0, 1]] * 3, [0.4, 1.0, 0.6], [0, 1, 2])], {"tip_width": 2})
    np.testing.assert_allclose(out, [[0, 26, 112.8], [0, 22, 118], [0, 14, 111.2]], atol=1e-12)


def test_displace_uses_every_component_of_the_vector():
    # -3 * 0.5 * (2, 0, -1) = (-3, 0, 1.5)
    out = apply_tools([[10, 10, 10]], [move([[2, 0, -1]], [0.5], [0])], {"tip_width": -3})
    np.testing.assert_allclose(out, [[7, 10, 11.5]], atol=1e-12)


def test_an_index_listed_twice_adds_twice_like_the_javascript():
    # 2 * 1 * (1,0,0) + 2 * 0.5 * (1,0,0) = (3,0,0)
    out = apply_tools([[0, 0, 0]], [move([[1, 0, 0], [1, 0, 0]], [1.0, 0.5], [0, 0])], {"tip_width": 2})
    np.testing.assert_allclose(out, [[3, 0, 0]], atol=1e-12)


def test_vertices_outside_indices_and_zero_or_missing_values_change_nothing():
    base = np.arange(12.0).reshape(4, 3)
    tools = [move([[1, 1, 1]], [1.0], [2])]
    np.testing.assert_array_equal(apply_tools(base, tools, {"tip_width": 5})[[0, 1, 3]], base[[0, 1, 3]])
    np.testing.assert_array_equal(apply_tools(base, tools, {}), base)
    np.testing.assert_array_equal(apply_tools(base, tools, {"tip_width": 0}), base)


def test_base_is_never_changed_and_the_result_is_a_new_array():
    base = np.zeros((2, 3))
    out = apply_tools(base, [move([[1, 1, 1]], [1.0], [0])], {"tip_width": 1})
    assert out is not base and not base.any() and out[0, 0] == 1


def test_rotate_is_right_handed_and_a_negative_value_turns_back():
    # +90 about z takes +x to +y; about y takes +x to -z; -90 about z takes +x to -y. Any axis length.
    np.testing.assert_allclose(rotate(np.array([[1, 0, 0.0]]), [0, 0, 5], 90), [[0, 1, 0]], atol=1e-12)
    np.testing.assert_allclose(rotate(np.array([[1, 0, 0.0]]), [0, 1, 0], 90), [[0, 0, -1]], atol=1e-12)
    np.testing.assert_allclose(rotate(np.array([[1, 0, 0.0]]), [0, 0, 5], -90), [[0, -1, 0]], atol=1e-12)


def test_rotate_120_degrees_about_the_oblique_axis_1_1_1_cycles_x_to_y_to_z():
    cycle = rotate(np.eye(3), [1, 1, 1], 120)
    np.testing.assert_allclose(cycle, [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-12)


def test_rotation_turns_about_the_pivot():
    # 180 about z through (2, 1, 0) takes (3, 1, 0) to (1, 1, 0).
    out = spin([3, 1, 0], turn([0, 0, 1], [2, 1, 0], [1.0], [0]), 180)
    np.testing.assert_allclose(out, [1, 1, 0], atol=1e-12)


def test_the_weight_scales_the_angle():
    # weight 0.5 and value 90 turn (1, 0, 0) by 45 degrees about z.
    out = spin([1, 0, 0], turn([0, 0, 1], [0, 0, 0], [0.5], [0]), 90)
    np.testing.assert_allclose(out, [1 / ROOT_SQRT, 1 / ROOT_SQRT, 0], atol=1e-12)


def test_two_tools_add_their_deltas_from_the_base_position():
    # v (0,22,116), pivot (0,30,100), +90 about +x: offset (y,z) (-8,16) -> (-16,-8), so (14,92), delta -8,-24
    # Plus +2 in z from the other tool: (0,14,94). Turning the moved point (0,22,118) instead gives (0,12,92).
    tools = [move([[0, 0, 1]], [1.0], [0]), turn([1, 0, 0], [0, 30, 100], [1.0], [0])]
    out = apply_tools([[0, 22, 116]], tools, {"tip_width": 2, "tip_rotation": 90})
    np.testing.assert_allclose(out, [[0, 14, 94]], atol=1e-12)


def test_the_order_of_the_tools_does_not_change_the_result():
    rng = np.random.default_rng(3)
    base = rng.uniform(-20, 20, (30, 3))
    tools = [turn(rng.normal(size=3), rng.normal(size=3), rng.uniform(0, 1, 12).tolist(), list(range(12)))]
    tools += [move(rng.normal(size=(12, 3)).tolist(), rng.uniform(0, 1, 12).tolist(), list(range(6, 18)))]
    tools += [turn([0, 1, 0], [1, 2, 3], [1.0] * 8, list(range(10, 18)), "tip_projection")]
    values = {"tip_rotation": 9.5, "tip_width": -2.5, "tip_projection": 14}
    expected = apply_tools(base, tools, values)
    for order in ([2, 1, 0], [1, 2, 0], [0, 2, 1]):
        np.testing.assert_allclose(apply_tools(base, [tools[i] for i in order], values), expected, atol=1e-12)


def test_seam_copies_with_the_same_weight_move_identically():
    base = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6.0]])
    tools = [move([[0.3, -1, 2]] * 2, [0.7, 0.7], [0, 1]), turn([1, 2, 3], [0, 0, 1], [0.6, 0.6], [0, 1])]
    out = apply_tools(base, tools, {"tip_width": 1.5, "tip_rotation": 12})
    np.testing.assert_array_equal(out[0], out[1])
    assert not np.array_equal(out[0], base[0])


@pytest.mark.parametrize(
    "tool",
    [
        move([[1, 0, 0]], [1.0], [3]),  # index past the last vertex
        move([[1, 0, 0]], [1.0], [-1]),  # would silently wrap
        move([[1, 0, 0]] * 2, [1.0], [0, 1]),  # two indices, one weight
    ],
)
def test_a_tool_that_does_not_fit_the_mesh_is_an_error(tool):
    with pytest.raises(ValueError, match="tip_width"):
        apply_tools(np.zeros((3, 3)), [tool], {"tip_width": 1})


def test_a_value_that_is_not_a_number_is_an_error():
    with pytest.raises(ValueError, match="nan"):
        apply_tools(np.zeros((1, 3)), [move([[1, 0, 0]], [1.0], [0])], {"tip_width": float("nan")})


def test_weld_groups_joins_points_closer_than_half_a_cell_and_keeps_0_01_mm_apart_points_separate():
    group = weld_groups(np.array([[0, 0, 0], [0.001, 0, 0], [0.01, 0, 0.0]]))
    assert group[0] == group[1] and group[2] != group[0]


def test_a_counter_clockwise_triangle_in_the_xy_plane_faces_plus_z():
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    np.testing.assert_allclose(vertex_normals(triangle, [0, 1, 2]), [[0, 0, 1]] * 3)


def test_seam_copies_share_one_normal_halfway_between_their_faces():
    # Triangle A (v0 v1 v2) faces +z, triangle B (v3 v4 v5) faces +y; v3 repeats v0 and v5 repeats v1.
    # Face normals (0,0,1) and (0,1,0) have the same length, so v0, v3, v1 and v5 get (0,1,1)/sqrt(2).
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0.0]])
    n = vertex_normals(pos, [[0, 1, 2], [3, 4, 5]])
    half = 1 / ROOT_SQRT
    np.testing.assert_allclose(n[[0, 3, 1, 5]], [[0, half, half]] * 4, atol=1e-12)
    np.testing.assert_allclose(n[2], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(n[4], [0, 1, 0], atol=1e-12)


def test_importing_the_tools_loads_no_torch():
    code = "import sys, noseme_ml.tools; sys.exit('torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("fixture", GOLDEN, ids=lambda path: path.stem)  # skipped until the fixtures are in
def test_apply_tools_reproduces_every_golden_case_to_1e_6(fixture):
    fx = json.loads(fixture.read_text("utf-8"))
    base, tools = np.reshape(fx["base_positions_mm"], (-1, 3)), fx["tools_json"]["tools"]
    groups = weld_groups(base)
    for case in fx["cases"]:
        out = apply_tools(base, tools, case["values"])
        want = np.reshape(case["expected_positions_mm"], (-1, 3))
        np.testing.assert_allclose(out, want, atol=1e-6, rtol=0, err_msg=case["name"])
        normals = vertex_normals(out, fx["faces"])
        want = np.reshape(case["expected_normals"], (-1, 3))
        np.testing.assert_allclose(normals, want, atol=1e-6, rtol=0, err_msg=case["name"])
        np.testing.assert_allclose(apply_tools(base, tools[::-1], case["values"]), out, atol=1e-12, rtol=0)
        assert all(len(set(map(tuple, out[groups == g]))) == 1 for g in np.unique(groups))  # copies identical
