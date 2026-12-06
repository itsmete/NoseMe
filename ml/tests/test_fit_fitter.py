"""The Fitter wires the pieces: observations in, a head in the contract frame out."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding.geometry import similarity_transform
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


def given_scene(seed: int = 5):
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(seed), n_shape=6, noise_px=1.0)
    neutral = model.vertices(scene.shape, torch.zeros(2, dtype=model.dtype)).numpy()
    return Fitter(model, ids, eyeballs, toy_anchors(model, ids)), scene, neutral


def test_a_given_head_keeps_its_shape_while_cameras_focal_and_expression_are_fitted():
    fitter, scene, neutral = given_scene()
    turn = Rotation.from_euler("xyz", [20, -30, 10], degrees=True).as_matrix()
    before = fitter.model.flame.template.clone()

    result = fitter.for_given_shape().fit_given(scene.views, neutral @ turn.T + [50.0, -20.0, 300.0])

    assert not result.shape.any()  # no shape component was opened: the identity is in the vertices
    assert result.expression.any() and len(result.cameras) == 5
    assert result.rmse_px.max() < 2.5  # the noise level, as for a head the fit found itself
    scale, rot, shift = similarity_transform(result.vertices_mm, scene.vertices)
    gap = np.linalg.norm(scale * result.vertices_mm @ rot.T + shift - scene.vertices, axis=1)
    assert gap.max() < 0.5  # the photographed head, wherever the given one was in space (mm)
    assert torch.equal(fitter.model.flame.template, before)  # the fitter it was made from is untouched


def test_a_given_head_that_is_not_the_person_stays_as_given():
    fitter, scene, _ = given_scene()
    mean = fitter.model.flame.template.numpy().astype(float)

    result = fitter.for_given_shape().fit_given(scene.views, mean)

    assert not result.shape.any()
    assert result.rmse_px.max() > 1.5 * fitter.fit(scene.views).rmse_px.max()  # it cannot follow the photos
    posed = fitter.model.flame(None, torch.as_tensor(result.expression)[None].float())[0].numpy()
    scale, rot, shift = similarity_transform(result.vertices_mm, posed)
    gap = scale * result.vertices_mm @ rot.T + shift - posed
    assert np.abs(gap).max() < 1e-3  # the mean head with the fitted expression, nothing else (mm)


def test_one_given_shape_fitter_takes_one_head_after_another():
    fitter, scene, neutral = given_scene()
    given = fitter.for_given_shape()
    first = given.fit_given(scene.views, neutral)
    given.fit_given(scene.views, fitter.model.flame.template.numpy())  # another person in between

    again = given.fit_given(scene.views, neutral)

    np.testing.assert_allclose(again.vertices_mm, first.vertices_mm, atol=1e-6)


def test_fit_given_needs_a_given_shape_fitter_and_a_head_of_the_models_size():
    fitter, scene, neutral = given_scene()
    with pytest.raises(ValueError, match="for_given_shape"):
        fitter.fit_given(scene.views, neutral)
    with pytest.raises(ValueError, match=r"\(642, 3\)"):
        fitter.for_given_shape().fit_given(scene.views, neutral[:100])


def test_a_neutral_given_fit_leaves_the_expression_out_and_a_size_factor_scales_head_and_cameras():
    fitter, scene, neutral = given_scene()
    given = fitter.for_given_shape()
    plain = given.fit_given(scene.views, neutral)

    result = given.fit_given(scene.views, neutral, neutral=True, size=1.03)

    assert result.expression.any() and result.scale == pytest.approx(1.03 * plain.scale)
    scale, rot, shift = similarity_transform(result.vertices_mm, neutral)
    assert scale == pytest.approx(1 / result.scale, rel=1e-6)
    assert (
        np.abs(scale * result.vertices_mm @ rot.T + shift - neutral).max() < 1e-3
    )  # the given head, neutral
    expressed = np.linalg.norm(plain.vertices_mm - result.vertices_mm / 1.03, axis=1)
    assert expressed.max() > 0.1  # the plain fit keeps the expression (mm)
    for a, b in zip(
        result.cameras, plain.cameras, strict=True
    ):  # the same photos: pixels stay where they were
        np.testing.assert_allclose(a.rotation, b.rotation, atol=1e-9)
        np.testing.assert_allclose(a.translation, 1.03 * b.translation, rtol=1e-9)
