"""The fit keeps its head when the inputs are partly wrong: a bad EXIF focal, a few wild landmarks."""

import numpy as np

from noseme_ml.embedding.geometry import similarity_transform
from noseme_ml.fit import FitConfig, ViewObservation, fit_views
from noseme_ml.fit.camera import focal_px
from noseme_ml.fit.init import azimuth_of
from noseme_ml.fit.synthetic import render_scene, toy_head

NOISE = 1.5  # px per axis


def shape_gap_mm(model, raw, scene) -> float:
    """Mean landmark distance between the fitted and the true head, after removing rigid motion and scale."""
    got = model.points(raw.shape, raw.expression).numpy()
    want = model.points(scene.shape, scene.expression).numpy()
    s, r, t = similarity_transform(got, want)
    return float(np.linalg.norm(s * got @ r.T + t - want, axis=1).mean())


def test_a_focal_that_exif_got_wrong_by_8_percent_is_pulled_back():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(5), n_shape=6, noise_px=1.0, focal_35mm=26.0)
    wrong = [ViewObservation(v.landmarks_px, v.image_size, 28.0) for v in scene.views]  # 7.7 percent too long
    true_f = focal_px(26.0, *scene.views[0].image_size)

    raw = fit_views(wrong, model, ids, FitConfig(focal_sigma=0.3))

    assert abs(raw.focal_px[0] / true_f - 1) < 0.04  # better than half the error it started with


def test_landmarks_that_are_wildly_wrong_are_ignored():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(7), n_shape=6, noise_px=NOISE)
    rng = np.random.default_rng(1)
    spoiled = []
    for view in scene.views:
        px = view.landmarks_px.copy()
        bad = rng.choice(468, size=40, replace=False)  # 9 percent of the points are 150 px off
        px[bad, :2] += rng.choice([-150.0, 150.0], size=(40, 2))
        spoiled.append(ViewObservation(px, view.image_size, view.focal_35mm))

    raw = fit_views(spoiled, model, ids)

    truth = [azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)]
    assert np.abs(raw.azimuth_deg - np.array(truth)).max() < 3.0
    assert (
        shape_gap_mm(model, raw, scene) < 2.0
    )  # the bad points are still in rmse_px, so judge the head instead


def test_a_hint_with_the_right_azimuth_gives_the_same_fit():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(9), n_shape=6, jitter=False, noise_px=NOISE)
    hinted = [
        ViewObservation(v.landmarks_px, v.image_size, v.focal_35mm, a)
        for v, a in zip(scene.views, (0, -45, 45, -90, 90), strict=True)
    ]
    free = fit_views(scene.views, model, ids)
    told = fit_views(hinted, model, ids)
    np.testing.assert_allclose(told.azimuth_deg, free.azimuth_deg, atol=1.0)


def test_the_five_view_fit_takes_well_under_the_budget_on_the_cpu():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(3), n_shape=6)
    raw = fit_views(scene.views, model, ids)
    assert raw.timings["total"] < 20.0
    assert raw.timings["init"] < raw.timings["total"]


def test_landmark_weights_of_zero_switch_those_landmarks_off():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(8), n_shape=6, noise_px=NOISE)
    spoiled = []
    for view in scene.views:
        px = view.landmarks_px.copy()
        px[:60, :2] += 120.0  # the first 60 landmarks are 120 px off in x and y
        spoiled.append(ViewObservation(px, view.image_size, view.focal_35mm))
    trust = np.ones(len(ids))
    trust[:60] = 0.0

    told = fit_views(spoiled, model, ids, landmark_weights=trust)

    truth = [azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)]
    assert np.abs(told.azimuth_deg - np.array(truth)).max() < 2.0
    assert shape_gap_mm(model, told, scene) < 1.0
    assert told.rmse_px.max() < 3 * NOISE  # the switched-off landmarks are not in the RMSE either
