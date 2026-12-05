"""The synthetic set on a toy head: no assets and no real faces. Expected numbers are worked out by hand."""

import json
from pathlib import Path

import numpy as np
import pytest

from noseme_ml.eval.dataset import (
    SynthSet,
    condition_of,
    generate,
    head_errors,
    load,
    make_scene,
    nose_distance,
    report_path,
    run,
    save,
    write_csv,
)
from noseme_ml.eval.harness import Head, World, score
from noseme_ml.eval.metrics import NoseLandmarks
from noseme_ml.eval.report import read_errors
from noseme_ml.fit.observation import FitError
from noseme_ml.fit.synthetic import toy_head


@pytest.fixture(scope="module")
def world():
    """The toy head of the harness tests: face is the front half, nose its eight most forward vertices."""
    model, _, eyeballs = toy_head(n_landmarks=468)
    x, z = model.flame.template[:, 0].numpy(), model.flame.template[:, 2].numpy()
    nose = np.argsort(-z)[:8]
    landmarks = NoseLandmarks(
        int(nose[0]), int(np.argmax(np.where(z > 50, x, -1e9))), int(np.argmin(np.where(z > 50, x, 1e9)))
    )
    return World(model, eyeballs, {"face": np.flatnonzero(z > 20), "nose": nose}, landmarks, lambda v: v)


def cell(i: int):
    c = condition_of(np.random.default_rng(0), i)
    return c.noise_px, c.bias_mm, c.pass_focal, c.n_views


def test_the_first_head_has_the_lowest_noise_no_bias_a_known_focal_and_3_views():
    assert cell(0) == (0.5, 0.0, True, 3)


def test_the_noise_goes_round_first_then_the_bias_then_the_focal_then_the_view_count():
    assert [cell(i)[0] for i in (1, 2, 3)] == [1.5, 3.0, 0.5]  # heads 0 to 2 differ in noise only
    assert cell(3)[1] == 1.0  # the bias changes after 3 heads
    assert cell(6)[2] is False  # the focal after 6
    assert cell(12)[3] == 5  # the view count after 12
    assert cell(23) == (3.0, 1.0, False, 5)  # the last of the 24 cells
    assert cell(24) == cell(0)


def test_head_sizes_stay_in_0_9_to_1_1_and_a_third_of_the_heads_have_a_wider_shape(world):
    sizes, sigmas = [], []
    for i in range(3000):
        c = condition_of(np.random.default_rng([0, i]), i)
        sizes.append(c.size)
        sigmas.append(c.shape_sigma)
    sizes, sigmas = np.array(sizes), np.array(sigmas)
    assert 0.9 <= sizes.min() < 0.91 and 1.09 < sizes.max() <= 1.1
    assert sigmas.min() == 1.0 and sigmas.max() <= 2.0
    assert (sigmas > 1.0).mean() == pytest.approx(1 / 3, abs=0.03)  # 3000 draws: three standard errors


def test_a_head_that_is_the_mean_head_moved_rigidly_has_nose_distance_0():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=(40, 3)) * 20
    angle = 0.3
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    truth = mean @ rot.T + [5.0, -2.0, 9.0]
    assert nose_distance(truth, mean, np.arange(30), np.arange(30, 40)) == pytest.approx(0.0, abs=1e-9)


def test_a_nose_3_mm_further_forward_than_the_mean_nose_is_nose_distance_3_when_the_face_stays_put():
    rng = np.random.default_rng(1)
    mean = rng.normal(size=(40, 3)) * 20
    truth = mean.copy()
    truth[30:, 2] += 3.0  # the nose moves; the face (rows 0 to 29) is the same, so the alignment is identity
    assert nose_distance(truth, mean, np.arange(30), np.arange(30, 40)) == pytest.approx(3.0)


def test_head_i_depends_on_the_seed_and_i_only_and_a_seed_or_an_index_change_gives_another_head(world):
    first, again = make_scene(world, 5, 2)[0], make_scene(world, 5, 2)[0]
    np.testing.assert_array_equal(first.vertices, again.vertices)
    np.testing.assert_array_equal(first.views[0].landmarks_px, again.views[0].landmarks_px)
    assert not np.array_equal(first.vertices, make_scene(world, 6, 2)[0].vertices)
    assert not np.array_equal(first.vertices, make_scene(world, 5, 3)[0].vertices)


def test_a_head_has_the_views_and_focal_of_its_cell_and_a_head_size_that_scales_its_vertices(world):
    three, five, hidden = make_scene(world, 0, 0), make_scene(world, 0, 12), make_scene(world, 0, 6)
    assert [len(s.views) for s, _ in (three, five)] == [3, 5]
    assert {v.focal_35mm for v in three[0].views} == {26.0}
    assert {v.focal_35mm for v in hidden[0].views} == {None}
    scene, cond = three
    unit = world.model.vertices(scene.shape, scene.expression).numpy()
    np.testing.assert_allclose(scene.vertices, unit * cond.size, rtol=1e-12)


def test_the_true_shape_is_the_next_6_normal_draws_after_the_conditions_times_the_heads_sigma(world):
    i = next(i for i in range(50) if condition_of(np.random.default_rng([0, i]), i).shape_sigma > 1.5)
    rng = np.random.default_rng([0, i])
    sigma = condition_of(rng, i).shape_sigma
    expected = rng.standard_normal(6) * sigma  # the toy head has 6 shape components
    np.testing.assert_allclose(make_scene(world, 0, i)[0].shape.numpy(), expected, rtol=0, atol=1e-15)


@pytest.fixture(scope="module")
def two_cycles(world) -> SynthSet:
    return generate(world, 48, seed=3)


def test_any_24_heads_in_a_row_cover_each_of_the_24_cells_once(two_cycles):
    c = two_cycles.conditions
    for start in (0, 24):
        cells = {
            (c["noise_px"][i], c["bias_mm"][i], bool(c["pass_focal"][i]), int(c["n_views"][i]))
            for i in range(start, start + 24)
        }
        assert len(cells) == 24


def test_a_set_of_3_is_the_first_3_heads_of_a_set_of_5_and_another_seed_gives_other_heads(world):
    a, b = generate(world, 5, seed=5), generate(world, 3, seed=5)
    np.testing.assert_array_equal(a.shape[:3], b.shape)
    np.testing.assert_array_equal(a.landmarks[:3], b.landmarks)
    assert not np.array_equal(generate(world, 3, seed=6).shape, b.shape)


def test_a_reloaded_head_has_exactly_the_vertices_and_photos_it_was_made_with(world, tmp_path):
    save(generate(world, 4, seed=1), tmp_path)
    back = load(tmp_path)
    for i in range(4):
        made, cond = make_scene(world, 1, i)
        again = back.scene(i, world)
        np.testing.assert_array_equal(again.vertices, made.vertices)  # exact, not close
        assert len(again.views) == len(made.views) == cond.n_views
        for got, want in zip(again.views, made.views, strict=True):
            np.testing.assert_array_equal(got.landmarks_px, want.landmarks_px)
            assert (got.focal_35mm, got.image_size) == (want.focal_35mm, want.image_size)
        np.testing.assert_array_equal(again.rotation, made.rotation)
        np.testing.assert_array_equal(again.translation, made.translation)


def test_a_head_with_3_views_has_3_and_one_with_5_has_5_and_no_focal_means_none(world, two_cycles):
    c = two_cycles.conditions
    three, five = int(np.flatnonzero(c["n_views"] == 3)[0]), int(np.flatnonzero(c["n_views"] == 5)[0])
    assert len(two_cycles.scene(three, world).views) == 3
    assert len(two_cycles.scene(five, world).views) == 5
    assert np.isnan(two_cycles.landmarks[three, 3:]).all()  # the unused views are NaN, not zero
    hidden = int(np.flatnonzero(~c["pass_focal"])[0])
    assert {v.focal_35mm for v in two_cycles.scene(hidden, world).views} == {None}
    assert {v.focal_35mm for v in two_cycles.scene(0, world).views} == {26.0}


def test_the_set_records_its_seed_counts_conditions_and_code_version(world, two_cycles, tmp_path):
    save(two_cycles, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert (manifest["seed"], manifest["heads"], manifest["views"][:3]) == (
        3,
        48,
        ["front", "right45", "left45"],
    )
    assert manifest["conditions"]["noise_px"] == [0.5, 1.5, 3.0]
    assert manifest["conditions"]["bias_mm"] == [0.0, 1.0]
    assert manifest["code_version"]
    assert (manifest["image_size"], manifest["focal_35mm"]) == ([1000, 1333], 26.0)


def test_a_set_is_stored_without_vertices_at_under_25_kb_a_head(two_cycles, tmp_path):
    save(two_cycles, tmp_path)
    # 5 views x 478 landmarks x 2 pixels x 4 bytes = 19 kB at most; the 5023 vertices of a FLAME head would
    # add 120 kB (float64)
    assert (tmp_path / "heads.npz").stat().st_size / len(two_cycles) < 25_000


def test_a_set_that_is_already_there_is_not_replaced_unless_asked(two_cycles, tmp_path):
    save(two_cycles, tmp_path)
    with pytest.raises(FileExistsError, match="--force"):
        save(two_cycles, tmp_path)
    save(two_cycles, tmp_path, force=True)


def truths_of(data, world):
    """The true head and size of each scene, keyed by its first photo, for a fake fitter to hand back."""
    scenes = [data.scene(i, world) for i in range(len(data))]
    return {
        s.views[0].landmarks_px.tobytes(): Head(s.vertices, float(data.conditions["size"][i]))
        for i, s in enumerate(scenes)
    }


def test_a_head_2_mm_to_the_left_is_a_2_mm_error_in_the_head_frame_and_none_after_a_rigid_alignment(world):
    truth = world.model.flame.template.numpy().astype(np.float64)
    errors = head_errors(truth + [2.0, 0, 0], truth, world)
    assert (errors["face_frame"], errors["nose_frame"]) == pytest.approx((2.0, 2.0))
    for name in ("face", "nose", "pronasale", "tip_projection", "alar_base_width"):
        assert errors[name] == pytest.approx(0.0, abs=1e-9)


def test_a_tip_3_mm_too_far_forward_is_3_mm_of_pronasale_error_and_one_eighth_of_it_over_the_nose(world):
    truth = world.model.flame.template.numpy().astype(np.float64)
    pred = truth.copy()
    pred[world.nose.pronasale, 2] += 3.0
    errors = head_errors(pred, truth, world)
    assert errors["nose_frame"] == pytest.approx(3.0 / 8)  # one of the eight nose vertices is 3 mm off
    assert errors["face_frame"] == pytest.approx(3.0 / len(world.regions["face"]))
    assert errors["alar_base_width"] == pytest.approx(0.0, abs=1e-9)  # a distance survives any rigid move


def test_the_per_head_errors_average_to_what_the_harness_scores_over_the_same_heads(world):
    rng = np.random.default_rng(2)
    truth = np.stack([world.model.flame.template.numpy().astype(np.float64) * s for s in (0.9, 1.0, 1.1)])
    pred = truth + rng.normal(size=truth.shape) * 0.7
    rows = [head_errors(p, t, world) for p, t in zip(pred, truth, strict=True)]
    harness = score(pred, truth, world)
    for name in ("face", "nose", "pronasale", "tip_projection", "alar_base_width"):
        assert np.mean([r[name] for r in rows]) == pytest.approx(harness["rigid"][name].mean)
    assert np.mean([r["face_frame"] for r in rows]) == pytest.approx(harness["none"]["face"].mean)


def test_a_fitter_that_returns_the_true_head_has_no_error_and_5_view_heads_get_the_3_view_fit_too(
    world, two_cycles
):
    truths = truths_of(two_cycles, world)
    calls = []

    def fit(views):
        calls.append(len(views))
        return truths[views[0].landmarks_px.tobytes()]

    rows = run(world, two_cycles, fit, limit=24)
    assert len(rows) == 24 and sum(r["failed"] for r in rows) == 0
    assert max(abs(r["face"]) for r in rows) < 1e-9
    five = [r for r in rows if r["n_views"] == 5]
    assert len(five) == 12 and all(r["v3_face"] < 1e-9 for r in five)
    assert all(np.isnan(r["v3_face"]) for r in rows if r["n_views"] == 3)
    assert (
        calls.count(3) == 12 + 12 + 1 and calls.count(5) == 12
    )  # 3-view heads, the 3-view refits and the warmup


def test_a_head_the_fitter_refuses_is_a_failed_row_with_its_message_and_the_run_goes_on(world, two_cycles):
    truths = truths_of(two_cycles, world)
    bad = two_cycles.scene(1, world).views[0].landmarks_px.tobytes()

    def fit(views):
        if views[0].landmarks_px.tobytes() == bad:
            raise FitError(0, "no head fits")
        return truths[views[0].landmarks_px.tobytes()]

    rows = run(world, two_cycles, fit, limit=3)
    assert [r["failed"] for r in rows] == [0, 1, 0]
    assert rows[1]["error"] == "FitError: view 0: no head fits"
    assert np.isnan(rows[1]["face"]) and np.isnan(rows[1]["seconds"])


def test_the_csv_reads_back_with_the_conditions_as_numbers_and_the_missing_errors_empty(
    world, two_cycles, tmp_path
):
    truths = truths_of(two_cycles, world)
    rows = run(world, two_cycles, lambda v: truths[v[0].landmarks_px.tobytes()], limit=13)
    write_csv(rows, tmp_path / "out" / "errors.csv")
    table = read_errors(tmp_path / "out" / "errors.csv")
    assert table["id"].tolist() == list(range(13))
    assert table["n_views"].tolist() == [3.0] * 12 + [5.0]
    assert table["pass_focal"].tolist() == [float(f) for f in two_cycles.conditions["pass_focal"][:13]]
    assert np.isnan(table["v3_face"][0]) and table["v3_face"][12] < 1e-9


def test_a_head_fitted_5_percent_too_big_has_a_size_error_of_5_percent_and_none_once_the_size_is_known(
    world, two_cycles
):
    truths = truths_of(two_cycles, world)

    def fit(views):
        true = truths[views[0].landmarks_px.tobytes()]
        return Head(true.vertices * 1.05, true.scale * 1.05)  # the right shape, 5 percent bigger

    row = run(world, two_cycles, fit, limit=1)[0]
    assert row["size_error_pct"] == pytest.approx(5.0)
    assert row["face"] > 1.0  # a rigid alignment never removes a size error
    assert row["face_size_known"] == pytest.approx(0.0, abs=1e-9)
    assert row["nose_size_known"] == pytest.approx(0.0, abs=1e-9)
    assert row["scale"] == pytest.approx(row["size"] * 1.05)


def test_each_csv_has_its_own_report_file_so_the_mean_head_run_does_not_overwrite_the_fit_run():
    assert report_path(Path("outputs/synth/v1/errors.csv")) == Path("outputs/synth/v1/errors.md")
    assert report_path(Path("outputs/synth/v1/mean.csv")) == Path("outputs/synth/v1/mean.md")
