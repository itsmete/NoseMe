"""The Fitter wires the pieces: observations in, a head in the contract frame out."""

import numpy as np
import pytest
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.fit import FitError, Fitter, ViewObservation
from noseme_ml.fit.synthetic import render_scene, toy_anchors, toy_head


def test_a_fitter_built_from_parts_turns_five_views_into_a_head_in_the_contract_frame():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(11), n_shape=6, noise_px=1.0)
    fitter = Fitter(model, ids, eyeballs, toy_anchors(model, ids))

    result = fitter.fit(scene.views)

    assert result.vertices_mm.shape == (642, 3)
    assert len(result.cameras) == 5
    assert result.rmse_px.max() < 2.5  # noise of 1 px per axis gives 1.4
    # In the contract frame the tragions are on the X axis, at the same height and depth as the origin.
    left, right = (result.vertices_mm[i] for i in (fitter.anchors.tragion_left, fitter.anchors.tragion_right))
    np.testing.assert_allclose(left[1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(right[1:], 0.0, atol=1e-6)
    assert left[0] > 0 > right[0]  # +X is the person's left


def test_the_mean_head_is_in_the_contract_frame_with_the_tragions_on_the_x_axis():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    fitter = Fitter(model, ids, eyeballs, toy_anchors(model, ids))
    head = fitter.mean_head()
    assert head.shape == (642, 3)
    np.testing.assert_allclose(head[fitter.anchors.tragion_left][1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(head[fitter.anchors.tragion_right][1:], 0.0, atol=1e-9)
    assert head[fitter.anchors.tragion_left][0] > 0 > head[fitter.anchors.tragion_right][0]


def test_a_failed_fit_raises_its_error_and_frees_the_gpu_cache(monkeypatch):
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(2), n_shape=6)
    flat = np.zeros((478, 3), dtype=np.float32)
    flat[:, 0] = np.arange(478)  # every landmark on one line: no face
    views = [*scene.views[:2], ViewObservation(flat, scene.views[0].image_size, 26.0)]
    freed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(True))

    with pytest.raises(FitError, match="view 2"):
        Fitter(model, ids, eyeballs, toy_anchors(model, ids)).fit(views)

    assert freed == [True]


def test_warmup_runs_a_whole_fit_without_error():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    Fitter(model, ids, eyeballs, toy_anchors(model, ids)).warmup()


@pytest.mark.assets
def test_the_real_fitter_loads_once_and_keeps_its_model_on_the_chosen_device():
    folder = assets_dir() / "flame"
    if not all((folder / name).exists() for name in ("flame2023_Open.pkl", "mediapipe_dense_embedding.npz")):
        pytest.skip("needs flame2023_Open.pkl and the dense embedding in assets/flame")

    fitter = Fitter.load("cpu")

    assert Fitter.load("cpu") is fitter  # cached: one load per process and device
    assert fitter.model.n_landmarks == 468
    assert fitter.model.mean.device.type == "cpu"
    assert fitter.landmark_ids.tolist() == list(range(468))
    assert len(fitter.eyeballs["left"]) == len(fitter.eyeballs["right"]) == 546
