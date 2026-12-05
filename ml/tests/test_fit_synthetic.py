"""The synthetic photos must be what a pinhole camera would give, or every benchmark built on them lies."""

import numpy as np
import pytest

from noseme_ml.fit.camera import focal_px
from noseme_ml.fit.scale import IRIS_DIAMETER_MM, IRIS_RING
from noseme_ml.fit.synthetic import render_scene, toy_head

CLEAN = dict(noise_px=0.0, hidden_noise=0.0, jitter=False, azimuths=(0.0,), n_shape=6)


@pytest.fixture(scope="module")
def head():
    return toy_head(n_landmarks=468)


def test_a_front_photo_is_the_pinhole_image_of_the_landmarks_worked_out_by_hand(head):
    model, _, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(0), distance=400.0, **CLEAN)
    f = focal_px(26.0, 1000, 1333)
    x, y, z = model.points(scene.shape, scene.expression).T.numpy()
    # The front camera turns the head by diag(1, -1, -1) and stands 400 mm ahead of the origin.
    u, v = 500 + f * x / (400 - z), 666.5 - f * y / (400 - z)
    np.testing.assert_allclose(scene.views[0].landmarks_px[:468, 0], u, atol=1e-3)
    np.testing.assert_allclose(scene.views[0].landmarks_px[:468, 1], v, atol=1e-3)


def test_a_bigger_head_gives_the_same_landmark_pixels_but_an_iris_that_stays_11_7_mm(head):
    model, _, eyeballs = head
    scene_small = render_scene(model, eyeballs, np.random.default_rng(0), size=1.0, **CLEAN)
    small = scene_small.views[0].landmarks_px
    big = render_scene(model, eyeballs, np.random.default_rng(0), size=1.1, **CLEAN).views[0].landmarks_px
    np.testing.assert_allclose(small[:468], big[:468], atol=1e-3)
    ring = list(IRIS_RING["left"])
    width = lambda p: np.linalg.norm(p[ring[0], :2] - p[ring[2], :2])  # noqa: E731
    assert width(big) < width(small)  # farther away, so smaller: the iris did not grow with the head
    # The iris plane: the eyeball patch center plus sqrt(r^2 - 5.85^2) toward +Z, seen from 400 mm ahead.
    ball = scene_small.vertices[eyeballs["left"]]
    r = np.linalg.norm(ball - ball.mean(0), axis=1).mean()
    depth = 400.0 - (ball.mean(0)[2] + np.sqrt(max(r**2 - 5.85**2, 0.0)))
    assert width(small) == pytest.approx(focal_px(26.0, 1000, 1333) * IRIS_DIAMETER_MM / depth, rel=1e-3)


def test_a_fixed_offset_moves_the_landmarks_the_same_way_in_every_view(head):
    model, _, eyeballs = head
    two_fronts = {**CLEAN, "azimuths": (0.0, 0.0)}
    plain = render_scene(model, eyeballs, np.random.default_rng(0), **two_fronts)
    biased = render_scene(model, eyeballs, np.random.default_rng(0), bias_mm=2.0, **two_fronts)
    shift = [
        b.landmarks_px[:468] - p.landmarks_px[:468] for p, b in zip(plain.views, biased.views, strict=True)
    ]
    np.testing.assert_allclose(shift[0], shift[1], atol=1e-3)
    assert np.abs(shift[0]).mean() > 1.0  # 2 mm at 400 mm is several pixels


def test_every_landmark_goes_into_its_own_mediapipe_row_even_with_gaps_in_the_embedding():
    rows = np.arange(0, 400, 2)  # like the 105-point seed: row numbers with gaps
    model, _, eyeballs = toy_head(landmark_ids=rows)
    scene = render_scene(model, eyeballs, np.random.default_rng(0), distance=400.0, **CLEAN)

    px = scene.views[0].landmarks_px
    x, y, z = model.points(scene.shape, scene.expression).T.numpy()
    f = focal_px(26.0, 1000, 1333)
    np.testing.assert_allclose(px[rows, 0], 500 + f * x / (400 - z), atol=1e-3)
    np.testing.assert_allclose(px[rows, 1], 666.5 - f * y / (400 - z), atol=1e-3)
    assert not px[1:400:2, :2].any()  # the odd rows, which no landmark owns, stay empty


def test_a_landmark_row_that_is_an_iris_row_is_refused():
    model, _, eyeballs = toy_head(
        landmark_ids=np.arange(100, 100 + 300) + 100
    )  # rows 200..499 hold 469 to 472
    with pytest.raises(ValueError, match="iris"):
        render_scene(model, eyeballs, np.random.default_rng(0), **CLEAN)


def test_shape_sigma_1_gives_exactly_the_scene_of_before_and_2_gives_twice_the_shape_coefficients(head):
    model, _, eyeballs = head
    plain = render_scene(model, eyeballs, np.random.default_rng(5))
    same = render_scene(model, eyeballs, np.random.default_rng(5), shape_sigma=1.0)
    wide = render_scene(model, eyeballs, np.random.default_rng(5), shape_sigma=2.0)
    np.testing.assert_array_equal(same.shape.numpy(), plain.shape.numpy())
    np.testing.assert_array_equal(same.vertices, plain.vertices)
    np.testing.assert_array_equal(same.views[0].landmarks_px, plain.views[0].landmarks_px)
    np.testing.assert_allclose(wide.shape.numpy(), 2.0 * plain.shape.numpy(), rtol=0, atol=1e-15)
