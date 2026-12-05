"""Learned fit settings (#74): the unrolled fit steps, the scalar search and the on/off switch."""

import numpy as np
import pytest
import torch

import noseme_ml.fit.fitter as fitter_module
import noseme_ml.learn as learn
from noseme_ml.fit import Fitter
from noseme_ml.fit.multiview import FitConfig, fit_views
from noseme_ml.fit.synthetic import render_scene, toy_head
from noseme_ml.learn.train import head_error, refine, search_scalars

REGIONS = {"face": np.arange(642), "nose": np.arange(0, 642, 7)}  # toy head: all of it, and a part


@pytest.fixture(scope="module")
def toy():
    return toy_head(n_landmarks=468)


def test_steps_from_a_finished_fit_leave_the_head_where_it_is(toy):
    model, ids, eyeballs = toy
    scene = render_scene(model, eyeballs, np.random.default_rng(5), n_shape=6, noise_px=1.0)
    raw = fit_views(scene.views, model, ids)
    shape, expr = refine(model, ids, scene.views, raw, FitConfig(), torch.ones(468, dtype=torch.float64), 3)
    moved = model.vertices(shape, expr) - model.vertices(raw.shape, raw.expression)
    assert float(moved.norm(dim=-1).max()) < 0.02  # mm


def test_the_unrolled_gradient_of_a_trust_agrees_with_refitting_with_more_or_less_of_it(toy):
    model, ids, eyeballs = toy
    scene = render_scene(model, eyeballs, np.random.default_rng(6), n_shape=6, noise_px=0.5, bias_mm=1.0)
    trust = torch.ones(468, dtype=torch.float64, requires_grad=True)
    raw = fit_views(scene.views, model, ids)
    head_error(
        model, *refine(model, ids, scene.views, raw, FitConfig(), trust, 3), scene.vertices, REGIONS, 1.0
    ).backward()
    j = int(trust.grad.abs().argmax())

    def refit(t: float) -> float:
        raw = fit_views(scene.views, model, ids, landmark_weights=np.where(np.arange(468) == j, t, 1.0))
        return float(head_error(model, raw.shape, raw.expression, scene.vertices, REGIONS, 1.0))

    assert 0.5 < (refit(1.1) - refit(0.9)) / 0.2 / float(trust.grad[j]) < 2.0


def test_the_search_keeps_only_the_changes_that_lower_the_score():
    def score(c: FitConfig) -> float:
        return abs(np.log(c.sigma_rel / 0.06)) + abs(np.log(c.robust_c[0] / 5.0))

    found = search_scalars(score, FitConfig(), log=lambda _: None)
    assert found == FitConfig(sigma_rel=0.06, robust_c=(5.0, 2.5, 1.5, 1.5))


def test_learned_settings_come_back_as_saved_and_only_for_the_same_landmark_rows(tmp_path):
    path = tmp_path / "w.json"
    learn.save_settings({"sigma_rel": 0.05, "robust_c": [4.0, 2.0]}, [3, 1, 2], [0.5, 1.0, 1.5], "test", path)
    config, trust = learn.learned_settings(np.array([3, 1, 2]), path)
    assert config == FitConfig(sigma_rel=0.05, robust_c=(4.0, 2.0))
    np.testing.assert_array_equal(trust, [0.5, 1.0, 1.5])
    with pytest.raises(ValueError, match="other landmark rows"):
        learn.learned_settings(np.array([1, 2, 3]), path)


def test_the_fitter_takes_the_learned_settings_from_assets_only_when_switched_on(toy, tmp_path, monkeypatch):
    model, ids, eyeballs = toy
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    written = learn.save_settings({"shape_prior": 2.0}, ids, np.full(468, 0.5), "test")
    assert written == tmp_path / "learned" / "fit_weights.json"
    monkeypatch.setattr(fitter_module, "_load", lambda device, assets: Fitter(model, ids, eyeballs))
    monkeypatch.delenv("NOSEME_FIT_LEARNED", raising=False)
    assert Fitter.load("cpu").landmark_weights is None
    monkeypatch.setenv("NOSEME_FIT_LEARNED", "1")
    assert Fitter.load("cpu").config.shape_prior == 2.0
    assert Fitter.load("cpu").landmark_weights[0] == 0.5
    assert Fitter.load("cpu", learned=False).config == FitConfig()


def test_switching_on_without_a_learned_file_fails_at_load_naming_the_file_and_the_command(
    toy, tmp_path, monkeypatch
):
    model, ids, eyeballs = toy
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    monkeypatch.setattr(fitter_module, "_load", lambda device, assets: Fitter(model, ids, eyeballs))
    with pytest.raises(
        FileNotFoundError, match=r"learned/fit_weights\.json.*scripts/learn_fit_weights\.py train"
    ):
        Fitter.load("cpu", learned=True)
