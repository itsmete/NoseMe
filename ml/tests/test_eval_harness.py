"""The harness on a toy head: every expected number is worked out by hand, no assets and no real faces."""

import time
import types

import numpy as np
import pytest

import noseme_ml.fit
from noseme_ml.eval.fitters import make_fit, release
from noseme_ml.eval.harness import PROFILE_VIEWS, Head, World, evaluate, frame_mapper, make_scenes
from noseme_ml.eval.metrics import NoseLandmarks
from noseme_ml.fit.frame import Anchors
from noseme_ml.fit.init import azimuth_of
from noseme_ml.fit.observation import FitError
from noseme_ml.fit.synthetic import toy_head


@pytest.fixture(scope="module")
def world():
    """The toy head, 642 vertices of a 90 mm ellipsoid. Face: the front half. Nose: its eight most forward."""
    model, _, eyeballs = toy_head(n_landmarks=468)
    x, z = model.flame.template[:, 0].numpy(), model.flame.template[:, 2].numpy()
    nose = np.argsort(-z)[:8]
    landmarks = NoseLandmarks(
        pronasale=int(nose[0]),
        alar_crease_left=int(np.argmax(np.where(z > 50, x, -1e9))),
        alar_crease_right=int(np.argmin(np.where(z > 50, x, 1e9))),
    )
    regions = {"face": np.flatnonzero(z > 20), "nose": nose}
    return World(model, eyeballs, regions, landmarks, to_frame=lambda vertices: vertices)


@pytest.fixture(scope="module")
def scenes(world):
    return make_scenes(world, n=3, seed=7)


def fit_from(scenes, world, change=lambda head: head, fail=()):
    """A fitter that knows each scene's true head, hands it back changed, and fails on the scenes ``fail``."""
    truth = {id(s.views): world.to_frame(s.vertices) for s in scenes}
    bad = {id(scenes[i].views) for i in fail}

    def fit(views):
        if id(views) in bad:
            raise FitError(0, "no head fits")
        return change(truth[id(views)].copy())

    return fit


def azimuths(scene):
    return np.array([azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)])


def test_the_same_seed_gives_the_same_heads_whatever_the_number_of_heads(world):
    a, b = make_scenes(world, n=3, seed=5), make_scenes(world, n=2, seed=5)
    np.testing.assert_array_equal(a[1].vertices, b[1].vertices)
    assert not np.array_equal(a[1].vertices, make_scenes(world, n=2, seed=6)[1].vertices)


def test_a_scene_is_front_right45_left45_at_400_mm_with_a_26_mm_lens_and_profiles_add_right90_left90(world):
    scene, with_profiles = (
        make_scenes(world, n=1)[0],
        make_scenes(world, 1, views=("front", "right45", "left45", *PROFILE_VIEWS))[0],
    )
    assert [v.focal_35mm for v in scene.views] == [26.0] * 3
    np.testing.assert_allclose(np.linalg.norm(scene.translation, axis=1), 400.0)
    assert np.abs(azimuths(scene) - [0.0, -45.0, 45.0]).max() < 15.0  # the cameras jitter by about 4 degrees
    assert np.abs(azimuths(with_profiles) - [0.0, -45.0, 45.0, -90.0, 90.0]).max() < 15.0


def test_a_fitter_that_returns_the_true_head_has_no_error_at_all(world, scenes):
    result = evaluate(fit_from(scenes, world), scenes, world, warmup=False)
    assert (result.n_heads, result.n_failed) == (3, 0)
    for align in ("rigid", "none"):
        for stat in result.errors[align].values():
            assert (stat.mean, stat.p95) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_a_head_2_mm_to_the_left_is_a_2_mm_error_without_alignment_and_none_after_rigid_alignment(
    world, scenes
):
    errors = evaluate(fit_from(scenes, world, lambda h: h + [2.0, 0, 0]), scenes, world, warmup=False).errors
    for measure in ("face", "nose", "pronasale"):
        assert errors["none"][measure].mean == pytest.approx(2.0)
        assert errors["rigid"][measure].mean == pytest.approx(0.0, abs=1e-9)
    assert errors["none"]["tip_projection"].mean == 0.0  # a sideways shift does not change it
    assert errors["none"]["alar_base_width"].mean == 0.0


def test_a_tip_3_mm_too_far_forward_is_a_3_mm_pronasale_and_tip_projection_error_and_no_width_error(
    world, scenes
):
    def long_nose(head):
        head[world.nose.pronasale, 2] += 3.0
        return head

    errors = evaluate(fit_from(scenes, world, long_nose), scenes, world, warmup=False).errors["none"]
    assert errors["pronasale"].mean == pytest.approx(3.0)
    assert errors["tip_projection"].mean == pytest.approx(3.0)
    assert errors["alar_base_width"].mean == 0.0
    assert errors["nose"].mean == pytest.approx(3.0 / 8)  # one of the eight nose vertices is 3 mm off
    assert errors["face"].mean == pytest.approx(3.0 / len(world.regions["face"]))  # and one of the face's


def test_a_scene_the_fitter_refuses_is_counted_and_left_out_of_the_errors(world, scenes):
    result = evaluate(
        fit_from(scenes, world, lambda h: h + [1.0, 0, 0], fail=[1]), scenes, world, warmup=False
    )
    assert (result.n_heads, result.n_failed) == (2, 1)
    assert result.errors["none"]["face"].mean == pytest.approx(1.0)


def test_when_the_fitter_refuses_every_scene_there_is_nothing_to_score(world, scenes):
    with pytest.raises(RuntimeError, match="all 3 scenes"):
        evaluate(fit_from(scenes, world, fail=[0, 1, 2]), scenes, world, warmup=False)


def test_the_first_fit_is_an_untimed_warmup_and_each_head_is_timed_by_the_wall_clock(world, scenes):
    inner, calls = fit_from(scenes, world), []

    def fit(views):
        calls.append(views)
        time.sleep(0.2 if len(calls) == 1 else 0.03)  # a slow first call, then 30 ms per head
        return inner(views)

    seconds = evaluate(fit, scenes, world).seconds
    assert len(calls) == 4  # the warmup, then the three scenes
    assert 0.03 <= seconds.median < 0.1
    assert seconds.p95 < 0.1


def test_the_contract_frame_puts_the_tragion_midpoint_at_the_origin_and_the_persons_left_at_plus_x(world):
    vertices = world.model.flame.template.numpy().astype(np.float64)
    left, right = int(np.argmax(vertices[:, 0])), int(np.argmin(vertices[:, 0]))
    anchors = Anchors(tragion_left=left, tragion_right=right, lid_left=374, lid_right=145)
    moved = frame_mapper(world.model, anchors)(vertices @ np.diag([1, -1, -1.0]) + [5.0, 7.0, 9.0])
    half = np.linalg.norm(vertices[left] - vertices[right]) / 2
    np.testing.assert_allclose(moved[left], [half, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(moved[right], [-half, 0.0, 0.0], atol=1e-9)


def test_a_head_3_percent_too_big_is_off_as_delivered_and_exact_once_its_scale_is_taken_out(world, scenes):
    true = fit_from(scenes, world)
    result = evaluate(lambda views: Head(true(views) * 1.03, 1.03), scenes, world, warmup=False)
    face = world.regions["face"]
    radius = np.mean([np.linalg.norm(world.to_frame(s.vertices)[face], axis=1).mean() for s in scenes])
    assert result.errors["none"]["face"].mean == pytest.approx(0.03 * radius)  # each vertex 3 percent farther
    assert result.errors["rigid"]["face"].mean > 1.0  # a rigid alignment never removes a size error
    assert result.errors_true_scale["none"]["face"].mean == pytest.approx(0.0, abs=1e-9)
    assert result.errors_true_scale["rigid"]["nose"].mean == pytest.approx(0.0, abs=1e-9)
    assert result.scale.mean == pytest.approx(1.03)


def test_the_mean_head_baseline_gives_the_same_head_for_any_photos(world, scenes):
    name, fit = make_fit("mean", world)
    assert name == "mean"
    np.testing.assert_array_equal(fit(scenes[0].views), world.model.flame()[0].numpy())
    np.testing.assert_array_equal(fit(scenes[0].views), fit(scenes[1].views))


def test_auto_is_the_mean_head_when_noseme_ml_fit_has_no_fitter(world, monkeypatch):
    exports = {k: v for k, v in noseme_ml.fit._EXPORTS.items() if k != "Fitter"}
    monkeypatch.setattr(noseme_ml.fit, "_EXPORTS", exports)
    monkeypatch.delattr(noseme_ml.fit, "Fitter", raising=False)
    assert make_fit("auto", world)[0] == "mean"
    with pytest.raises(LookupError, match="not on master"):
        make_fit("fitter", world)
    release()  # nothing to unload: it must not fail


def test_auto_is_the_fitter_when_there_is_one_and_its_result_gives_the_head_and_the_scale(
    world, scenes, monkeypatch
):
    head, unloaded = np.full((5023, 3), 1.5), []

    class FakeFitter:
        @classmethod
        def load(cls, device=None):
            return cls()

        def fit(self, views):
            return types.SimpleNamespace(vertices_mm=head, scale=0.97)

        @classmethod
        def unload(cls):
            unloaded.append(True)

    monkeypatch.setattr(noseme_ml.fit, "Fitter", FakeFitter, raising=False)
    name, fit = make_fit("auto", world)
    got = fit(scenes[0].views)
    assert (name, got.vertices is head, got.scale) == ("fitter", True, 0.97)
    release()
    assert unloaded == [True]


def test_an_unknown_fitter_name_is_refused(world):
    with pytest.raises(ValueError, match="unknown fitter"):
        make_fit("magic", world)


def real_world() -> World:
    """Real FLAME from ``assets/flame``, or a skip like the other asset tests when its files are not there."""
    from noseme_ml.doctor import assets_dir
    from noseme_ml.eval.harness import load_world

    names = ("flame2023_Open.pkl", "mediapipe_dense_embedding.npz", "FLAME_masks.pkl")
    if not all((assets_dir() / "flame" / name).exists() for name in names):
        pytest.skip("needs flame2023_Open.pkl, the dense embedding and the masks in assets/flame")
    return load_world("cpu")


@pytest.mark.assets
def test_the_real_head_has_the_contract_masks_and_frame_and_the_mean_head_misses_a_random_head_by_mm():
    real = real_world()
    assert (len(real.regions["face"]), len(real.regions["nose"])) == (1787, 379)
    mean = real.mean_head
    np.testing.assert_allclose((mean[560] + mean[1935]) / 2, 0.0, atol=1e-4)  # the tragion midpoint
    assert mean[560][0] > 0 > mean[1935][0]  # the person's left is +X
    assert mean[real.nose.pronasale][2] > mean[:, 2].mean()  # the face looks toward +Z
    errors = evaluate(lambda views: mean, make_scenes(real, n=5), real, warmup=False).errors
    assert 1.5 < errors["rigid"]["face"].mean < 4.0  # 100 random shape components, 2.7 mm on 10 heads
    assert errors["none"]["face"].mean > errors["rigid"]["face"].mean


@pytest.mark.assets
def test_the_real_fitter_beats_the_mean_head_on_real_flame_scenes_in_the_same_frame(monkeypatch):
    # These landmarks are ideal. The shape map expects MediaPipe's errors and would cost 1 mm here (EVAL.md).
    monkeypatch.setenv("NOSEME_FIT_BIAS", "offsets")
    real = real_world()
    scenes = make_scenes(real, n=3)
    try:
        _, fit = make_fit("fitter", real, "cpu")
        fitted = evaluate(fit, scenes, real)
    finally:
        release()
    mean = evaluate(make_fit("mean", real)[1], scenes, real, warmup=False)
    assert fitted.errors["rigid"]["face"].mean < 1.5 < mean.errors["rigid"]["face"].mean
    assert fitted.errors["none"]["face"].mean < 3.0  # the head frames agree to a few mm
    assert 0.9 < fitted.scale.mean < 1.1
