"""The multi-view fit on a toy head where every true number is known (no assets, runs on the CPU)."""

import copy

import numpy as np
import pytest
import torch

from noseme_ml.embedding.geometry import similarity_transform
from noseme_ml.fit import LandmarkFlame, multiview
from noseme_ml.fit.init import azimuth_of
from noseme_ml.fit.multiview import FitConfig, fit_views
from noseme_ml.fit.observation import FitError, ViewObservation
from noseme_ml.fit.synthetic import render_scene, toy_head

NOISE = 1.5  # px per axis, so the expected radial RMSE is sqrt(2) * 1.5 = 2.1 px


@pytest.fixture(scope="module")
def head():
    return toy_head(n_landmarks=468)


def shape_gap_mm(model, raw, scene) -> float:
    """Mean landmark distance between the fitted and the true head, after removing rigid motion and scale."""
    got = model.points(raw.shape, raw.expression).numpy()
    want = model.points(scene.shape, scene.expression).numpy()
    s, r, t = similarity_transform(got, want)
    return float(np.linalg.norm(s * got @ r.T + t - want, axis=1).mean())


@pytest.fixture(scope="module")
def solved(head):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(3), n_shape=6, noise_px=NOISE)
    return scene, fit_views(scene.views, model, ids)


def test_every_view_ends_at_the_pixel_noise_level(solved):
    _, raw = solved
    assert raw.rmse_px.max() < 3.0  # noise alone gives 2.1; the toy fit has no model error to add
    assert raw.rmse_px.min() > 1.0  # it did not fit the noise away either


def test_the_cameras_end_up_at_the_true_azimuths(solved):
    scene, raw = solved
    truth = [azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)]
    assert np.abs(raw.azimuth_deg - np.array(truth)).max() < 2.0


def test_the_camera_distance_is_recovered_within_two_percent(solved):
    scene, raw = solved
    true_d = np.linalg.norm(scene.translation, axis=1)
    got_d = np.linalg.norm(raw.translation, axis=1)
    np.testing.assert_allclose(got_d, true_d, rtol=0.02)


def test_the_landmarks_of_the_fitted_head_are_within_a_millimeter_of_the_true_ones(head, solved):
    model, _, _ = head
    scene, raw = solved
    assert shape_gap_mm(model, raw, scene) < 1.0


def test_a_view_without_a_usable_face_raises_a_fit_error_naming_it(head):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(2), n_shape=6)
    flat = np.zeros((478, 3), dtype=np.float32)
    flat[:, 0] = np.arange(478)  # every landmark on one horizontal line: no head fits that
    views = [*scene.views[:2], ViewObservation(flat, scene.views[0].image_size, 26.0)]
    with pytest.raises(FitError, match="view 2") as err:
        fit_views(views, model, ids)
    assert err.value.view == 2


def test_rmse_stays_meaningful_when_landmark_weights_are_set(head):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(4), n_shape=6, noise_px=NOISE)
    plain = fit_views(scene.views, model, ids)
    halved = fit_views(scene.views, model, ids, landmark_weights=np.full(len(ids), 0.5))
    assert halved.rmse_px.min() > 1.0  # an empty mask would read 0
    np.testing.assert_allclose(halved.rmse_px, plain.rmse_px, rtol=0.25)


def test_the_written_out_jacobian_fits_the_same_head_as_autodiff(head):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(5), n_shape=6, noise_px=NOISE)
    trust = np.random.default_rng(6).uniform(0.5, 1.5, len(ids))  # uneven weights reach every column
    analytic, autodiff = (
        fit_views(scene.views, model, ids, FitConfig(jacobian=how), landmark_weights=trust)
        for how in ("analytic", "autodiff")
    )
    for name in ("rotation", "translation", "focal_px", "rmse_px"):
        np.testing.assert_allclose(getattr(analytic, name), getattr(autodiff, name), rtol=1e-8, atol=1e-8)
    for name in ("shape", "expression"):
        got, want = getattr(analytic, name).numpy(), getattr(autodiff, name).numpy()
        np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.fixture
def gpu(head):
    """A fresh copy of the toy model on the GPU, with no CUDA graphs yet."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    return LandmarkFlame(copy.deepcopy(head[0].flame).to("cuda"), copy.deepcopy(head[0].layer).to("cuda"))


@pytest.mark.gpu
def test_on_the_gpu_graphs_captured_once_fit_every_later_set_of_views_like_the_cpu(head, gpu):
    model, ids, eyeballs = head
    one, two = (render_scene(model, eyeballs, np.random.default_rng(seed), n_shape=6) for seed in (7, 8))
    for scene in (one, two, one):  # capture, then replay with other photos, then with the first ones again
        got, want = fit_views(scene.views, gpu, ids), fit_views(scene.views, model, ids)
        np.testing.assert_allclose(got.translation, want.translation, atol=1e-4)  # mm
        np.testing.assert_allclose(got.shape.cpu().numpy(), want.shape.numpy(), atol=1e-5)
    assert len(gpu.fit_graphs) == 1  # one kind of fit: five views, all with a focal length


@pytest.mark.gpu
def test_on_the_gpu_only_the_four_latest_kinds_of_fit_keep_their_graphs(head, gpu):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(7), n_shape=6)
    for sigma in (0.02, 0.03, 0.04, 0.05, 0.06):
        fit_views(scene.views, gpu, ids, FitConfig(sigma_rel=sigma))
    assert [cfg.sigma_rel for _, _, cfg in gpu.fit_graphs] == [0.03, 0.04, 0.05, 0.06]


def test_a_jacobian_setting_other_than_analytic_or_autodiff_is_refused():
    with pytest.raises(ValueError, match="'analytic' or 'autodiff', not 'numeric'"):
        FitConfig(jacobian="numeric")


def test_a_view_passes_both_hints_to_the_pose_start(head, monkeypatch):
    model, ids, eyeballs = head
    scene = render_scene(model, eyeballs, np.random.default_rng(5), n_shape=6, azimuths=(0.0, -45.0))
    views = [
        ViewObservation(v.landmarks_px, v.image_size, v.focal_35mm, measured, slot)
        for v, measured, slot in zip(scene.views, (None, -43.0), (0.0, -45.0), strict=True)
    ]
    seen = []
    real = multiview.initial_pose
    monkeypatch.setattr(multiview, "initial_pose", lambda *a: seen.append(a[-2:]) or real(*a))

    fit_views(views, model, ids)

    assert seen == [(None, 0.0), (-43.0, -45.0)]  # (measured yaw, slot angle) of each view
