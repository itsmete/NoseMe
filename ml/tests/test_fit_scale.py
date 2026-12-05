"""Metric scale from the iris, with the depth arithmetic done by hand."""

import math

import numpy as np
import pytest

from noseme_ml.fit.scale import IRIS_RING, IrisScale, head_scale, iris_diameter_px, iris_scale, iris_weight

FRONT = np.diag([1.0, -1.0, -1.0])  # a camera in front of the face
CENTERS = {"left": np.array([31.5, 22.0, 22.2]), "right": np.array([-31.5, 22.0, 22.2])}
RADIUS = 12.5
# The iris plane sits sqrt(12.5^2 - 5.85^2) = 11.0466 mm in front of the eyeball center, so a camera
# 500 mm from the origin sees it at depth 500 - 22.2 - 11.0466 = 466.7534 mm.
Z_MODEL = 500.0 - 22.2 - math.sqrt(12.5**2 - 5.85**2)


def iris_landmarks(width_px: float, side: str) -> np.ndarray:
    """478 landmarks with only the four ring points of one eye set, a circle of the given diameter."""
    out = np.zeros((478, 3))
    for k, i in enumerate(IRIS_RING[side]):
        angle = k * math.pi / 2
        out[i, :2] = 500 + width_px / 2 * np.array([math.cos(angle), math.sin(angle)])
    return out


def both_eyes(width_px: float) -> np.ndarray:
    out = iris_landmarks(width_px, "left")
    out[list(IRIS_RING["right"])] = iris_landmarks(width_px, "right")[list(IRIS_RING["right"])]
    return out


def measure(width_px: float, azimuth: float = 0.0, focal: float = 1000.0) -> IrisScale:
    return iris_scale(
        [both_eyes(width_px)], np.array([focal]), FRONT[None], np.array([[0.0, 0.0, 500.0]]),
        np.array([azimuth]), CENTERS, RADIUS,
    )  # fmt: skip


def test_the_iris_diameter_is_the_mean_of_both_diameters_for_a_round_iris():
    assert iris_diameter_px(iris_landmarks(30.0, "right"), "right") == pytest.approx(30.0)


def test_a_squeezed_iris_is_measured_by_its_longer_diameter():
    pts = iris_landmarks(30.0, "left")
    first, third = IRIS_RING["left"][0], IRIS_RING["left"][2]
    pts[first, 0] -= 6.0  # the horizontal diameter shrinks to 18 px: a turned eye
    pts[third, 0] += 6.0
    assert iris_diameter_px(pts, "left") == pytest.approx(30.0)


def test_an_iris_at_the_depth_the_fit_expects_gives_a_factor_of_one():
    width = 1000.0 * 11.7 / Z_MODEL  # 25.07 px
    result = measure(width)
    assert result.factor == pytest.approx(1.0, abs=1e-6)
    assert result.n_eyes == 2


def test_an_iris_that_looks_5_percent_smaller_means_the_head_is_5_percent_farther_and_bigger():
    width = 1000.0 * 11.7 / (Z_MODEL * 1.05)
    assert measure(width).factor == pytest.approx(1.05, abs=1e-6)


def test_views_turned_more_than_50_degrees_are_not_used():
    result = measure(25.0, azimuth=60.0)
    assert result.n_eyes == 0
    assert result.factor == 1.0


def test_an_iris_too_small_to_read_is_skipped():
    assert measure(1.0).n_eyes == 0  # a detection failure
    assert measure(11.0).n_eyes == 0  # a face far too small in the photo: a pixel of noise is 9 percent
    assert measure(13.0).n_eyes == 2


def test_with_no_reading_the_iris_has_no_say_and_with_a_clean_one_it_has_half():
    assert iris_weight(IrisScale(1.0, 0, 0.0)) == 0.0
    assert iris_weight(IrisScale(1.0, 10_000, 0.0)) == pytest.approx(0.04**2 / (2 * 0.04**2), rel=1e-3)
    assert iris_weight(IrisScale(1.0, 4, 0.10)) < iris_weight(
        IrisScale(1.0, 4, 0.01)
    )  # noisy readings count less


def test_head_scale_follows_a_sound_reading_part_of_the_way():
    sure = IrisScale(1.08, 10_000, 0.0)  # weight 0.5, so the head grows by sqrt(1.08)
    assert head_scale(sure) == pytest.approx(1.08**0.5, rel=1e-3)


@pytest.mark.parametrize("factor", [0.61, 0.80, 1.20, 1.60])
def test_head_scale_ignores_an_iris_factor_no_head_could_have(factor):
    assert head_scale(IrisScale(factor, 6, 0.05)) == 1.0


def test_head_scale_is_one_without_a_reading():
    assert head_scale(IrisScale(1.0, 0, 0.0)) == 1.0
