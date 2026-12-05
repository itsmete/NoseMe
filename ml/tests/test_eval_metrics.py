"""The shared error metrics, against numbers worked out by hand on a cube and a three-point nose."""

import subprocess
import sys

import numpy as np
import pytest

from noseme_ml.eval import NoseLandmarks, Stat, alar_base_width, nose_errors, tip_projection, vertex_error

# A cube of 10 mm sides centered on the origin: vertices at (+-5, +-5, +-5), 8.66 mm from the center.
CUBE = np.array([[x, y, z] for x in (-5.0, 5.0) for y in (-5.0, 5.0) for z in (-5.0, 5.0)])


def turn_about_z(points: np.ndarray, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return points @ rot.T


def test_stat_of_1_to_100_has_mean_50_5_median_50_5_and_p95_95_05():
    stat = Stat.of(np.arange(1, 101))
    assert (stat.mean, stat.median) == (50.5, 50.5)
    assert stat.p95 == pytest.approx(95.05)  # 1 + 0.95 * 99


def test_a_cube_shifted_by_1_mm_is_1_mm_off_without_alignment_and_exact_with_rigid_alignment():
    shifted = CUBE + np.array([1.0, 0.0, 0.0])
    assert vertex_error(shifted, CUBE) == Stat(1.0, 1.0, 1.0)
    rigid = vertex_error(shifted, CUBE, align="rigid")
    assert (rigid.mean, rigid.median, rigid.p95) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_a_turned_and_shifted_cube_is_exact_with_rigid_alignment():
    moved = turn_about_z(CUBE, 30.0) + np.array([3.0, -2.0, 1.0])
    assert vertex_error(moved, CUBE, align="rigid").p95 == pytest.approx(0.0, abs=1e-9)
    assert vertex_error(moved, CUBE).mean > 3.0


def test_rigid_alignment_never_removes_a_size_error():
    big = (
        CUBE * 1.1
    )  # each vertex moves 0.1 * 5 * sqrt(3) = 0.866 mm outward, and no rigid motion can undo that
    stat = vertex_error(big, CUBE, align="rigid")
    assert stat.mean == pytest.approx(0.8660254, abs=1e-6)
    assert stat.p95 == pytest.approx(0.8660254, abs=1e-6)


def test_only_the_vertices_of_the_region_are_scored():
    pred = CUBE.copy()
    pred[:4] += np.array([2.0, 0.0, 0.0])  # the first four vertices are 2 mm off
    assert vertex_error(pred, CUBE, region=np.array([0, 1, 2, 3])).mean == 2.0
    assert vertex_error(pred, CUBE, region=np.array([4, 5, 6, 7])).mean == 0.0
    everything = vertex_error(pred, CUBE)
    assert (everything.mean, everything.median, everything.p95) == (1.0, 1.0, 2.0)  # four 0s and four 2s


def test_alignment_fitted_on_other_vertices_does_not_hide_an_error_in_the_region():
    pred = CUBE.copy()
    pred[:4] += np.array([2.0, 0.0, 0.0])
    rest = np.array([4, 5, 6, 7])  # an undisturbed square: the best rigid motion on it is no motion
    assert vertex_error(
        pred, CUBE, region=np.array([0, 1, 2, 3]), align="rigid", align_on=rest
    ).mean == pytest.approx(2.0)
    assert (
        vertex_error(pred, CUBE, region=np.array([0, 1, 2, 3]), align="rigid").mean < 2.0
    )  # fitted on all: partly hidden


def test_several_heads_are_pooled_and_aligned_one_by_one():
    heads = np.stack([CUBE + [1.0, 0, 0], turn_about_z(CUBE, 20.0) + [3.0, 0, 0]])
    truth = np.stack([CUBE, CUBE])
    pooled = vertex_error(heads, truth)
    assert pooled.mean > 1.0  # the first head is 1 mm off, the second more
    assert vertex_error(heads, truth, align="rigid").p95 == pytest.approx(0.0, abs=1e-9)


def test_an_unknown_alignment_is_refused():
    with pytest.raises(ValueError, match="align"):
        vertex_error(CUBE, CUBE, align="similarity")  # type: ignore[arg-type]


# A tiny "nose": 6 vertices; 0 is the tip, 1 and 2 the alar creases.
NOSE = NoseLandmarks(pronasale=0, alar_crease_left=1, alar_crease_right=2)
HEAD = np.array(
    [[0.0, 0.0, 30.0], [15.0, 0.0, 14.0], [-15.0, 0.0, 10.0], [0, 20.0, 5.0], [0, -20.0, 5.0], [0, 0, 0.0]]
)


def test_tip_projection_is_the_tip_z_minus_the_alar_crease_midpoint_z():
    assert tip_projection(HEAD, NOSE) == 18.0  # 30 - (14 + 10) / 2
    taller = HEAD.copy()
    taller[0, 2] = 28.0
    assert list(tip_projection(np.stack([HEAD, taller]), NOSE)) == [18.0, 16.0]


def test_alar_base_width_is_the_distance_between_the_two_creases():
    assert alar_base_width(HEAD, NOSE) == pytest.approx(np.sqrt(30.0**2 + 4.0**2))  # 30.2655


def test_moving_the_tip_forward_by_2_mm_is_a_2_mm_tip_and_projection_error_and_no_width_error():
    pred = HEAD.copy()
    pred[0, 2] += 2.0
    errors = nose_errors(pred, HEAD, NOSE)
    assert errors["pronasale"].mean == 2.0
    assert errors["tip_projection"].mean == 2.0
    assert errors["alar_base_width"].mean == 0.0


def test_a_wider_nose_is_a_width_error_equal_to_the_extra_width():
    pred = HEAD.copy()
    pred[1, 0] += 1.5
    pred[2, 0] -= 1.5  # each crease 1.5 mm farther out: 3 mm wider, and the z values are untouched
    errors = nose_errors(pred, HEAD, NOSE)
    assert errors["alar_base_width"].mean == pytest.approx(
        np.sqrt(33.0**2 + 4.0**2) - np.sqrt(30.0**2 + 4.0**2)
    )
    assert errors["tip_projection"].mean == 0.0


def test_the_landmarks_of_a_mean_head_are_its_most_forward_nose_vertex_and_its_widest_ones():
    mean = np.array([[0, 0, 0], [0, 0, 0], [-14.0, 0, 8.0], [3.0, 0, 9.0], [0.5, 1, 31.0], [16.0, 0, 7.0]])
    nose = np.array([2, 3, 4, 5])  # vertices 0 and 1 are not in the nose mask
    assert NoseLandmarks.from_mean(mean, nose) == NoseLandmarks(
        pronasale=4, alar_crease_left=5, alar_crease_right=2
    )


def test_importing_the_metrics_does_not_import_torch():
    code = "import sys, noseme_ml.eval; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
