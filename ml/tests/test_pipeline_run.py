"""reconstruct on invented photos, a stand-in detector and a stand-in head: stages, progress and errors."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from PIL import Image
from pygltflib import GLTF2
from scipy.spatial import ConvexHull
from test_export_mesh import read_glb
from test_qc_fakes import FakeDetector, face, textured

import noseme_ml.export
from noseme_ml import CaptureSet, PhotoRejected, ReconstructionError, reconstruct
from noseme_ml.doctor import assets_dir
from noseme_ml.export import UVMesh
from noseme_ml.fit import smirk
from noseme_ml.fit.frame import DEFAULT_ANCHORS
from noseme_ml.fit.observation import FitError
from noseme_ml.pipeline import run
from noseme_ml.pipeline.fit import HeadFit
from noseme_ml.pipeline.messages import STAGE_FAILED, STAGES
from noseme_ml.pipeline.models import Models, load_models

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
H = 1000
WIDTH = {"front": 400, "right45": 402, "left45": 404}  # the stand-in detector tells photos apart by width
YAW = {"front": 2.0, "right45": -43.0, "left45": 43.0}


@pytest.fixture(autouse=True)
def models(monkeypatch) -> Models:
    """A 90 mm sphere of 5023 points with the 95 seam copies of the real template, and a faked detector."""
    rng = np.random.default_rng(0)
    points = rng.normal(size=(5023, 3))
    points *= 90 / np.linalg.norm(points, axis=1, keepdims=True)
    source = np.r_[np.arange(5023), np.arange(95)]
    mesh = UVMesh(faces=ConvexHull(points).simplices, uv=rng.random((5118, 2)), source=source)
    detector = FakeDetector({WIDTH[v]: face(WIDTH[v], H, YAW[v]) for v in WIDTH})
    stand_in = Models(mesh, points, detector)
    monkeypatch.setattr(run, "get_models", lambda: stand_in)
    monkeypatch.setattr(run, "fit_head", lambda views, models: HeadFit(models.mean_head_mm))  # no real fit
    return stand_in


@pytest.fixture
def capture(tmp_path) -> CaptureSet:
    for view, width in WIDTH.items():
        Image.fromarray(textured(width, H)).save(tmp_path / f"{view}.png")
    return CaptureSet(**{view: tmp_path / f"{view}.png" for view in WIDTH})


def validate(name: str, path: Path) -> None:
    schema = json.loads((CONTRACTS / f"{name}.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(json.loads(path.read_text(encoding="utf-8")))


def test_reconstruct_writes_the_mesh_files_and_json_that_match_their_schemas(capture, tmp_path):
    reconstruct(capture, tmp_path / "out")

    out = tmp_path / "out"
    names = [
        "head.glb",
        "head.mtl",
        "head.obj",
        "landmarks.json",
        "report.json",
        "texture.png",
        "tools.json",
        "views.json",
    ]
    assert sorted(p.name for p in out.iterdir()) == names
    for name in ("landmarks", "report", "tools", "views"):
        validate(name, out / f"{name}.json")
    assert GLTF2.load(str(out / "head.glb")).accessors[0].count == 5118  # POSITION of the one primitive
    tools = json.loads((out / "tools.json").read_text())
    assert tools["mesh"]["vertex_count"] == 5118 and len(tools["tools"]) == 12  # the stand-in gets them too
    assert all(0 <= i < 5118 for tool in tools["tools"] for i in tool["indices"])


def test_progress_covers_every_stage_in_order_from_0_to_1(capture, tmp_path):
    events = []

    reconstruct(capture, tmp_path / "out", lambda stage, fraction: events.append((stage, fraction)))

    assert list(dict.fromkeys(stage for stage, _ in events)) == list(STAGES)
    for stage in STAGES:
        fractions = [f for s, f in events if s == stage]
        assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert [f for s, f in events if s == "landmarks"] == pytest.approx([0, 1 / 3, 2 / 3, 1])  # one per photo


class Cancelled(Exception):
    pass


@pytest.mark.parametrize("at", [("qc", 0.0), ("landmarks", 1 / 3), ("export", 0.5), ("export", 1.0)])
def test_an_exception_from_on_progress_comes_out_unchanged(capture, tmp_path, at):
    error = Cancelled("the user pressed cancel")

    def on_progress(stage, fraction):
        if (stage, fraction) == at:
            raise error

    with pytest.raises(Cancelled) as raised:
        reconstruct(capture, tmp_path / "out", on_progress)

    assert raised.value is error  # not wrapped, not replaced by a ReconstructionError


def test_a_missing_required_photo_is_rejected_by_qc_before_any_other_stage(capture, tmp_path):
    stages = set()

    with pytest.raises(PhotoRejected) as raised:
        reconstruct(CaptureSet(front=capture.front), tmp_path / "o", lambda stage, _: stages.add(stage))

    assert raised.value.qc_report.ok is False and stages == {"qc"}


@pytest.mark.parametrize(
    ("stage", "module", "name"), [("fit", run, "fit_head"), ("export", noseme_ml.export, "write_json_files")]
)
def test_a_failing_stage_becomes_a_reconstruction_error_with_its_turkish_message(
    capture, tmp_path, monkeypatch, stage, module, name
):
    boom = RuntimeError("CUDA out of memory")

    def broken(*args):
        raise boom

    monkeypatch.setattr(module, name, broken)

    with pytest.raises(ReconstructionError) as raised:
        reconstruct(capture, tmp_path / "out")

    assert (raised.value.stage, raised.value.message) == (stage, STAGE_FAILED[stage])
    assert raised.value.__cause__ is boom


def test_a_model_that_cannot_be_loaded_is_a_qc_error_with_a_turkish_message(capture, tmp_path, monkeypatch):
    def missing():
        raise FileNotFoundError("flame2023_Open.pkl")

    monkeypatch.setattr(run, "get_models", missing)

    with pytest.raises(ReconstructionError) as raised:
        reconstruct(capture, tmp_path / "out")

    assert (raised.value.stage, raised.value.message) == ("qc", STAGE_FAILED["qc"])


def test_a_fit_error_names_the_photo_to_retake(capture, tmp_path, monkeypatch):
    def refuse(views, models):
        raise FitError(1, "no head pose fits")  # the second photo: right45

    monkeypatch.setattr(run, "fit_head", refuse)

    with pytest.raises(ReconstructionError) as raised:
        reconstruct(capture, tmp_path / "out")

    assert raised.value.stage == "fit" and raised.value.message.startswith("Sağ çapraz (45°) fotoğrafındaki")


def test_the_fit_gets_one_observation_per_photo_with_its_measured_yaw_slot_angle_and_width(
    capture, tmp_path, monkeypatch
):
    seen = []

    def spy(views, models):
        seen.extend(views)
        return HeadFit(models.mean_head_mm)

    monkeypatch.setattr(run, "fit_head", spy)

    reconstruct(capture, tmp_path / "out")

    assert [(v.azimuth_deg, v.azimuth_fallback_deg, v.image_size[0]) for v in seen] == [
        (2.0, 0.0, 400),
        (-43.0, -45.0, 402),
        (43.0, 45.0, 404),
    ]
    assert seen[0].landmarks_px.shape == (478, 3)


def read_report(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def test_the_report_holds_every_stage_time_the_views_used_and_the_versions(capture, tmp_path):
    result = reconstruct(capture, tmp_path / "out")

    report = read_report(tmp_path / "out")
    assert result.out_dir == tmp_path / "out" and list(result.stage_ms) == list(STAGES)
    assert result.files == sorted(p.name for p in result.out_dir.iterdir())
    assert [stage["id"] for stage in report["stages"]] == list(STAGES)
    assert report["total_ms"] == pytest.approx(sum(stage["ms"] for stage in report["stages"]), abs=0.5)
    assert report["ok"] is True and "metrics" not in report  # the stub fit measured nothing
    assert report["inputs"] == {"views_used": ["front", "right45", "left45"], "video_frames_used": 0}
    assert report["versions"]["landmark_rules"] == "template rules v0, approximate"
    assert report["versions"]["shape"] == "multi-view landmark fit (FLAME 2023 shape)"  # the default


def test_with_smirk_the_fit_gets_the_head_of_the_front_photo_and_the_report_names_the_source(
    capture, tmp_path, monkeypatch, models
):
    asked, fitted = [], []
    head = models.mean_head_mm * 1.1

    def smirk_head(rgb, landmarks_px):
        asked.append((rgb.shape, landmarks_px.shape))
        return head

    def fit_given_head(views, head_mm):
        fitted.append((len(views), head_mm))
        return HeadFit(head_mm)

    monkeypatch.setattr(run, "smirk_head", smirk_head)
    monkeypatch.setattr(run, "fit_given_head", fit_given_head)
    monkeypatch.setattr(run, "fit_head", lambda views, models: pytest.fail("the landmark fit ran"))

    reconstruct(capture, tmp_path / "out")

    assert asked == [((H, WIDTH["front"], 3), (478, 3))]  # the front photo and its landmarks, once
    assert len(fitted) == 1 and fitted[0][0] == 3 and fitted[0][1] is head
    assert read_report(tmp_path / "out")["versions"]["shape"] == smirk.VERSION
    for name in ("landmarks", "report", "tools", "views"):
        validate(name, tmp_path / "out" / f"{name}.json")
    assert GLTF2.load(str(tmp_path / "out" / "head.glb")).accessors[0].count == 5118  # the same topology


def test_smirk_asked_for_but_absent_falls_back_to_the_landmark_fit(capture, tmp_path, monkeypatch):
    monkeypatch.setenv("NOSEME_SHAPE", "smirk")
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path / "no assets"))
    monkeypatch.setattr(smirk, "_LOADED", {})
    monkeypatch.setattr(run, "fit_given_head", lambda views, head: pytest.fail("there is no SMIRK head"))

    reconstruct(capture, tmp_path / "out")

    assert read_report(tmp_path / "out")["versions"]["shape"] == "multi-view landmark fit (FLAME 2023 shape)"


def test_a_fit_error_on_a_smirk_head_names_the_photo_too(capture, tmp_path, monkeypatch, models):
    def refuse(views, head_mm):
        raise FitError(2, "no head pose fits")

    monkeypatch.setattr(run, "smirk_head", lambda rgb, landmarks_px: models.mean_head_mm)
    monkeypatch.setattr(run, "fit_given_head", refuse)

    with pytest.raises(ReconstructionError) as raised:
        reconstruct(capture, tmp_path / "out")

    assert raised.value.stage == "fit" and raised.value.message.startswith("Sol çapraz (45°) fotoğrafındaki")


def test_qc_warnings_and_an_unused_video_are_in_the_report(capture, tmp_path):
    Image.fromarray(textured(WIDTH["right45"], H, contrast=0)).save(capture.right45)  # a flat, blurry photo
    capture = capture.model_copy(update={"video": tmp_path / "clip.mp4"})  # never opened

    reconstruct(capture, tmp_path / "out")

    report = read_report(tmp_path / "out")
    assert [(w["code"], w["severity"], w.get("view")) for w in report["warnings"]] == [
        ("blurry", "warning", "right45"),
        ("video_unusable", "info", "video"),
    ]
    validate("report", tmp_path / "out" / "report.json")


def test_the_fit_numbers_go_into_the_metrics_by_view_name(capture, tmp_path, monkeypatch):
    iris = SimpleNamespace(factor=1.02, n_eyes=4, spread=0.01)

    def measured(views, models):
        return HeadFit(models.mean_head_mm, iris=iris, rmse_px=np.array([2.1, 2.8, 2.6]), pitch_deg=8.0)

    monkeypatch.setattr(run, "fit_head", measured)

    reconstruct(capture, tmp_path / "out")

    assert read_report(tmp_path / "out")["metrics"] == {
        "landmark_rmse_px": {"front": 2.1, "right45": 2.8, "left45": 2.6},
        "iris": {"factor": 1.02, "n_eyes": 4, "spread": 0.01},
        "pitch_deg": 8.0,
    }
    validate("report", tmp_path / "out" / "report.json")


@pytest.mark.assets
def test_the_real_flame_head_is_written_with_the_tragion_midpoint_at_the_origin(
    models, capture, tmp_path, monkeypatch
):
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    real = dataclasses.replace(load_models(), detector=models.detector)  # real FLAME and UVs, invented photos
    monkeypatch.setattr(run, "get_models", lambda: real)

    reconstruct(capture, tmp_path / "out")

    gltf, _, accessor = read_glb(tmp_path / "out" / "head.glb")
    tragions = [DEFAULT_ANCHORS.tragion_left, DEFAULT_ANCHORS.tragion_right]
    midpoint_mm = accessor(0)[real.mesh.first_copy(5023)[tragions]].mean(0) * 1000
    np.testing.assert_allclose(midpoint_mm, 0, atol=0.1)
    assert gltf.accessors[0].count == 5118
    for name in ("landmarks", "report", "tools", "views"):
        validate(name, tmp_path / "out" / f"{name}.json")
