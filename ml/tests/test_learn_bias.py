"""The landmark offsets on a toy head, where the answer is known."""

import numpy as np
import pytest
import torch

from noseme_ml.fit import LandmarkFlame
from noseme_ml.fit.synthetic import render_scene, toy_head
from noseme_ml.learn.bias import FILE, load_bias, measure_bias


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


def test_a_missing_file_means_no_offsets_and_other_rows_are_refused(tmp_path):
    ids = np.arange(5)
    assert load_bias(ids, tmp_path) is None
    (tmp_path / "learned").mkdir()
    np.savez(tmp_path / FILE, landmark_ids=ids, offset=np.ones((5, 3)))
    assert load_bias(ids, tmp_path).shape == (5, 3)
    with pytest.raises(ValueError, match="other landmark rows"):
        load_bias(np.arange(6), tmp_path)
