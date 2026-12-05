"""The fit calibration (landmark offsets and the shape map) on a toy head, where the answer is known."""

import numpy as np
import pytest
import torch

from noseme_ml.fit import LandmarkFlame
from noseme_ml.fit.multiview import fit_views
from noseme_ml.fit.synthetic import render_scene, toy_head
from noseme_ml.learn.bias import FILE, learn_shape_map, load_bias, measure_bias


@pytest.fixture(scope="module")
def head():
    return toy_head(n_landmarks=468)


def test_the_offsets_that_made_the_landmarks_are_measured_back(head):
    model, ids, eyeballs = head
    true = np.random.default_rng(0).normal(0, 3.0, (468, 3))
    reader = LandmarkFlame(model.flame, model.layer, offset=true)  # plays MediaPipe: reads beside the surface
    views = {"azimuths": (0.0, -45.0, 45.0), "n_shape": 6, "noise_px": 0.5, "hidden_noise": 0.0}
    scenes = [render_scene(reader, eyeballs, np.random.default_rng([1, i]), **views) for i in range(12)]
    offset, before, after = measure_bias(model, ids, scenes)
    # the depth of a point that only one side view sees stays loose
    assert np.median(np.linalg.norm(offset - true, axis=1)) < 1.0
    assert before.mean() > 3.0 and after.mean() < 0.5


def test_surface_points_ignore_the_offset_and_points_carry_it(head):
    model, _, _ = head
    moved = LandmarkFlame(model.flame, model.layer, offset=np.full((468, 3), 2.0))
    zero_s, zero_e = torch.zeros(6, dtype=model.dtype), torch.zeros(2, dtype=model.dtype)
    on_surface = model.points(zero_s, zero_e)
    torch.testing.assert_close(moved.surface_points(zero_s, zero_e), on_surface, atol=1e-4, rtol=0)
    torch.testing.assert_close(moved.points(zero_s, zero_e), on_surface + 2.0)


def test_the_fit_ends_on_the_mapped_shape(head):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(3), n_shape=6)
    plain = fit_views(scene.views, model, ids)
    shape_map = np.concatenate([0.5 * np.eye(6), np.zeros((1, 6))])  # halve every coefficient
    halved = fit_views(scene.views, LandmarkFlame(model.flame, model.layer, shape_map=shape_map), ids)
    torch.testing.assert_close(halved.shape, 0.5 * plain.shape, atol=1e-6, rtol=0)
    assert halved.rmse_px.max() < 3 * plain.rmse_px.max() + 5  # the poses were refitted to the new shape


def test_the_shape_map_finds_a_linear_relation():
    rng = np.random.default_rng(0)
    fitted, mix = rng.normal(size=(400, 8)), rng.normal(size=(8, 5))
    true = fitted @ mix + 0.7
    learned = learn_shape_map(fitted, true, n_in=8, ridge=1e-9)
    np.testing.assert_allclose(learned[:-1], mix, atol=1e-5)
    np.testing.assert_allclose(learned[-1], 0.7, atol=1e-5)


def test_a_missing_file_means_no_calibration_and_other_rows_are_refused(tmp_path):
    ids = np.arange(5)
    assert load_bias(ids, tmp_path) == (None, None)
    (tmp_path / "learned").mkdir()
    np.savez(tmp_path / FILE, landmark_ids=ids, offset=np.ones((5, 3)), shape_map=np.zeros((3, 2)))
    offset, shape_map = load_bias(ids, tmp_path)
    assert offset.shape == (5, 3) and shape_map.shape == (3, 2)
    with pytest.raises(ValueError, match="other landmark rows"):
        load_bias(np.arange(6), tmp_path)
