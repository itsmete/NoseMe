"""reconstruct on invented photos, a stand-in detector and a stand-in head: stages, progress and errors."""

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from PIL import Image
from pygltflib import GLTF2
from scipy.spatial import ConvexHull
from test_qc_fakes import FakeDetector, face, textured

import noseme_ml.export
from noseme_ml import CaptureSet, PhotoRejected, ReconstructionError, reconstruct
from noseme_ml.export import UVMesh
from noseme_ml.fit.observation import FitError
from noseme_ml.pipeline import run
from noseme_ml.pipeline.fit import HeadFit
from noseme_ml.pipeline.messages import STAGE_FAILED, STAGES
from noseme_ml.pipeline.models import Models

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
    names = ["head.glb", "head.mtl", "head.obj", "landmarks.json", "texture.png", "tools.json", "views.json"]
    assert sorted(p.name for p in out.iterdir()) == names
    for name in ("landmarks", "tools", "views"):
        validate(name, out / f"{name}.json")
    assert GLTF2.load(str(out / "head.glb")).accessors[0].count == 5118  # POSITION of the one primitive
    assert json.loads((out / "tools.json").read_text())["mesh"]["vertex_count"] == 5118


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


def test_a_fit_error_names_the_photo_to_retake(capture, tmp_path, monkeypatch):
    def refuse(views, models):
        raise FitError(1, "no head pose fits")  # the second photo: right45

    monkeypatch.setattr(run, "fit_head", refuse)

    with pytest.raises(ReconstructionError) as raised:
        reconstruct(capture, tmp_path / "out")

    assert raised.value.stage == "fit" and raised.value.message.startswith("Sağ çapraz (45°) fotoğrafındaki")


def test_the_fit_gets_one_observation_per_photo_with_its_azimuth_and_width(capture, tmp_path, monkeypatch):
    seen = []

    def spy(views, models):
        seen.extend(views)
        return HeadFit(models.mean_head_mm)

    monkeypatch.setattr(run, "fit_head", spy)

    reconstruct(capture, tmp_path / "out")

    assert [(v.azimuth_deg, v.image_size[0]) for v in seen] == [(0.0, 400), (-45.0, 402), (45.0, 404)]
    assert seen[0].landmarks_px.shape == (478, 3)
