"""warmup and the model cache, the Turkish messages, the fit seam, and what importing loads."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from noseme_ml.doctor import assets_dir
from noseme_ml.pipeline import models
from noseme_ml.pipeline.fit import fit_head
from noseme_ml.pipeline.messages import FIT_PHOTO_UNUSABLE, STAGE_FAILED, STAGES


@pytest.fixture
def counted_loads(monkeypatch):
    loads = []
    monkeypatch.setattr(models, "_MODELS", None)
    monkeypatch.setattr(
        models, "load_models", lambda: loads.append(1) or models.Models("mesh", np.zeros((1, 3)), "detector")
    )
    return loads


def test_warmup_loads_once_and_reconstruct_gets_the_same_models_without_loading(counted_loads):
    models.warmup()
    models.warmup()

    assert counted_loads == [1]
    assert models.get_models() is models.get_models() and counted_loads == [1]


def test_get_models_loads_them_when_the_api_did_not_call_warmup(counted_loads):
    assert models.get_models().detector == "detector" and counted_loads == [1]


def test_every_stage_has_a_turkish_failure_message_in_contract_order():
    assert STAGES == ("qc", "landmarks", "fit", "nose", "texture", "tools", "export")
    assert all(message.endswith("deneyin.") for message in STAGE_FAILED.values())
    assert FIT_PHOTO_UNUSABLE.format(view="Ön").startswith("Ön fotoğrafındaki")


def test_fit_head_runs_the_fitter_on_the_views(monkeypatch):
    from noseme_ml.fit import Fitter

    seen = []
    fitter = SimpleNamespace(fit=lambda views: seen.append(views) or "the fit")
    monkeypatch.setattr(Fitter, "load", classmethod(lambda cls, device=None, assets=None: fitter))

    assert fit_head(["view"], models.Models("mesh", np.zeros((1, 3)), "detector")) == "the fit"
    assert seen == [["view"]]


@pytest.mark.parametrize(
    "statement",
    [
        "from noseme_ml import warmup, reconstruct",
        "from noseme_ml import warmup",
        "import noseme_ml.export.vertices",
    ],
)
def test_warmup_and_the_vertex_table_load_no_heavy_library_on_import(statement):
    code = f"{statement}\nimport sys\nassert not {{'torch', 'mediapipe', 'cv2'}} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
    code = "from noseme_ml import warmup; assert warmup.__module__ == 'noseme_ml.pipeline.models'"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.assets
def test_the_real_models_hold_the_mean_head_with_the_tragion_midpoint_at_the_origin():
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    from noseme_ml.export.vertices import LANDMARKS

    real = models.load_models()

    head = real.mean_head_mm
    assert (real.mesh.n_vertices, head.shape) == (5118, (5023, 3))
    tragions = head[[LANDMARKS["tragion_left"][0], LANDMARKS["tragion_right"][0]]]
    np.testing.assert_allclose(tragions.mean(0), 0, atol=0.1)
    assert tragions[0, 0] > 70 > -70 > tragions[1, 0]  # +X is the person's left, ear to ear about 144 mm
    assert head[LANDMARKS["pronasale"][0], 2] > 100 and "nose" in real.masks  # the face looks toward +Z
