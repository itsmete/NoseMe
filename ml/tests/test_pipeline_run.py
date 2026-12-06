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
from noseme_ml.fit import smirk, vggt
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
    inputs = report["inputs"]
    assert (inputs["views_used"], inputs["video_frames_used"]) == (["front", "right45", "left45"], 0)
    assert inputs["items"] == [  # the stub fit has no cameras: QC's angles, the pitch with its sign turned
        {"source": view, "yaw_deg": YAW[view], "pitch_deg": 0.0, "roll_deg": 0.0, "used": True}
        for view in WIDTH
    ]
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


def test_with_vggt_the_fit_gets_smirks_head_refined_by_vggt_and_the_report_names_the_source(
    capture, tmp_path, monkeypatch, models
):
    smirks, refined, seen, fitted = models.mean_head_mm * 1.1, models.mean_head_mm * 1.2, [], []

    def vggt_head(head_mm, images, views, observations):
        seen.append((head_mm is smirks, sorted(images), list(views), len(observations)))
        return refined

    def fit_given_head(views, head_mm, vggt=False):
        fitted.append((head_mm is refined, vggt))
        return HeadFit(head_mm)

    monkeypatch.setattr(run, "smirk_head", lambda rgb, landmarks_px: smirks)
    monkeypatch.setattr(run, "vggt_head", vggt_head)
    monkeypatch.setattr(run, "fit_given_head", fit_given_head)

    reconstruct(capture, tmp_path / "out")

    assert seen == [(True, ["front", "left45", "right45"], ["front", "right45", "left45"], 3)]
    assert fitted == [(True, True)]  # the refined head, neutral and with the size factor
    assert read_report(tmp_path / "out")["versions"]["shape"] == vggt.VERSION


def test_vggt_asked_for_but_absent_keeps_smirks_head(capture, tmp_path, monkeypatch, models):
    monkeypatch.setenv("NOSEME_SHAPE", "vggt")
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path / "no assets"))
    monkeypatch.setattr(vggt, "_LOADED", {})
    fitted = []

    def fit_given_head(views, head_mm, vggt=False):
        fitted.append(vggt)
        return HeadFit(head_mm)

    monkeypatch.setattr(run, "smirk_head", lambda rgb, landmarks_px: models.mean_head_mm)
    monkeypatch.setattr(run, "fit_given_head", fit_given_head)

    reconstruct(capture, tmp_path / "out")

    assert fitted == [False]
    assert read_report(tmp_path / "out")["versions"]["shape"] == smirk.VERSION


def camera(azimuth_deg: float, elevation_deg: float = 0.0) -> SimpleNamespace:
    """A camera on a circle around the head, ``elevation_deg`` above the Frankfurt plane."""
    a, e = np.radians([azimuth_deg, elevation_deg])
    toward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])  # head to camera
    right = np.cross([0.0, 1.0, 0.0], toward)
    right /= np.linalg.norm(right)
    return SimpleNamespace(rotation=np.stack([right, -np.cross(toward, right), -toward]))


def test_extras_are_posed_on_the_fitted_head_and_named_by_their_place_in_the_list(
    capture, models, tmp_path, monkeypatch
):
    extras = {410: 20.0, 412: None, 414: -60.0, 416: 9.0}  # width -> QC's yaw; 412 has no face
    for width, yaw in extras.items():
        Image.fromarray(textured(width, H)).save(tmp_path / f"x{width}.png")
        if yaw is not None:
            models.detector.by_width[width] = face(width, H, yaw)
    capture = capture.model_copy(update={"extras": [tmp_path / f"x{w}.png" for w in extras]})
    fitted, asked = [], []

    def fit(views, models):
        fitted.extend(views)
        return HeadFit(models.mean_head_mm, cameras=(camera(1.0), camera(-44.0), camera(46.0)))

    def place(fit, views):
        asked.extend(views)
        return [camera(24.0, -30.0), None, camera(6.0)]  # no pose explains the second one

    monkeypatch.setattr(run, "fit_head", fit)
    monkeypatch.setattr(run, "place_views", place)
    report = run.write_report
    monkeypatch.setattr(run, "write_report", lambda job: (fitted.append(job), report(job)))

    reconstruct(capture, tmp_path / "out")

    job = fitted.pop()
    assert len(fitted) == 3  # only the slot photos shape the head
    assert [(round(v.azimuth_deg, 6), v.azimuth_fallback_deg, v.image_size[0]) for v in asked] == [
        (20.0, None, 410),
        (-60.0, None, 414),
        (9.0, None, 416),
    ]
    assert job.views == ["front", "right45", "left45", "extra_0", "extra_3"]
    assert list(job.images) == job.views and len(job.observations) == len(job.fit.cameras) == 5
    inputs = read_report(tmp_path / "out")["inputs"]
    assert inputs["views_used"] == ["front", "right45", "left45", "extra"]
    assert inputs["items"][0] == {
        "source": "front", "yaw_deg": 1.0, "pitch_deg": 0.0, "roll_deg": 0.0, "used": True
    }  # fmt: skip
    assert inputs["items"][3:] == [
        {"source": "extra", "extra_index": 0, "yaw_deg": 24.0, "pitch_deg": -30.0, "roll_deg": 0.0,
         "used": True},
        {"source": "extra", "extra_index": 1, "used": False, "reason": "no_face"},
        {"source": "extra", "extra_index": 2, "yaw_deg": -60.0, "pitch_deg": 0.0, "roll_deg": 0.0,
         "used": False, "reason": "angle_unknown"},
        {"source": "extra", "extra_index": 3, "yaw_deg": 6.0, "pitch_deg": 0.0, "roll_deg": 0.0,
         "used": True},
    ]  # fmt: skip
    validate("report", tmp_path / "out" / "report.json")


def test_video_frames_are_posed_like_extras_and_counted_in_the_report(capture, tmp_path, monkeypatch):
    from noseme_ml.pipeline import video

    def frames(path, detector, shown, settings=None):
        yield 0.5
        seen = face(410, H, 25.0)
        metrics = SimpleNamespace(yaw_deg=25.0, pitch_deg=4.0, roll_deg=0.0, blur_score=50.0)
        picture = textured(410, H)
        return [
            video.Frame(0, 0.0, (410, H), seen, metrics, "blurry"),
            video.Frame(3, 0.1, (410, H), seen, metrics, None, picture),
        ]

    cameras = (camera(1.0), camera(-44.0), camera(46.0))
    monkeypatch.setattr(video, "pick_frames", frames)
    monkeypatch.setattr(run, "fit_head", lambda views, models: HeadFit(models.mean_head_mm, cameras=cameras))
    monkeypatch.setattr(run, "place_views", lambda fit, views: [camera(28.0, 10.0)])
    capture = capture.model_copy(update={"video": tmp_path / "clip.mp4"})

    reconstruct(capture, tmp_path / "out")

    report = read_report(tmp_path / "out")
    inputs = report["inputs"]
    assert (
        inputs["views_used"] == ["front", "right45", "left45", "video"] and inputs["video_frames_used"] == 1
    )
    assert inputs["items"][3:] == [
        {"source": "video", "frame": 0, "time_s": 0.0, "yaw_deg": 25.0, "pitch_deg": -4.0, "roll_deg": 0.0,
         "used": False, "reason": "blurry"},
        {"source": "video", "frame": 3, "time_s": 0.1, "yaw_deg": 28.0, "pitch_deg": 10.0, "roll_deg": 0.0,
         "used": True},
    ]  # fmt: skip
    assert report["warnings"] == []  # a video that gave a view is not "unusable"
    validate("report", tmp_path / "out" / "report.json")


def test_of_many_posed_views_twelve_are_used_and_the_rest_are_duplicates(capture, tmp_path, monkeypatch):
    from noseme_ml.pipeline import video

    yaws = [-80.0 + 5.0 * i for i in range(30)]  # 30 frames from one side to the other, the last sharpest

    def frames(path, detector, shown, settings=None):
        yield 0.5
        seen, picture = face(410, H, 25.0), textured(410, H)
        metrics = [
            SimpleNamespace(yaw_deg=y, pitch_deg=0.0, roll_deg=0.0, blur_score=50.0 + i)
            for i, y in enumerate(yaws)
        ]
        return [video.Frame(i, i / 10, (410, H), seen, m, None, picture) for i, m in enumerate(metrics)]

    cameras = (camera(1.0), camera(-44.0), camera(46.0))
    monkeypatch.setattr(video, "pick_frames", frames)
    monkeypatch.setattr(run, "fit_head", lambda views, models: HeadFit(models.mean_head_mm, cameras=cameras))
    posed = [None, *(camera(yaw) for yaw in yaws[1:])]  # no pose explains the first frame
    monkeypatch.setattr(run, "place_views", lambda fit, views: posed)
    held = {}
    report = run.write_report
    monkeypatch.setattr(run, "write_report", lambda job: (held.update(job=job), report(job)))
    capture = capture.model_copy(update={"video": tmp_path / "clip.mp4"})

    reconstruct(capture, tmp_path / "out")

    job, inputs = held["job"], read_report(tmp_path / "out")["inputs"]
    assert inputs["video_frames_used"] == 12 and len(job.views) == len(job.fit.cameras) == 15
    assert list(job.images) == job.views  # a picture that is not used is let go
    items = inputs["items"][3:]
    assert [item.get("reason") for item in items].count("duplicate") == 17
    assert items[0] == {"source": "video", "frame": 0, "time_s": 0.0, "yaw_deg": -80.0, "pitch_deg": 0.0,
                        "roll_deg": 0.0, "used": False, "reason": "angle_unknown"}  # fmt: skip
    assert all(item["used"] == ("reason" not in item) for item in items)
    used = [item["yaw_deg"] for item in items if item["used"]]
    assert used == sorted(used) and used[0] <= -70 and used[-1] == 65  # both ends, in the inputs' order
    validate("report", tmp_path / "out" / "report.json")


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


def test_a_90_degree_slot_photo_without_a_face_waits_to_be_posed_by_its_outline(capture, tmp_path):
    Image.fromarray(textured(420, H)).save(tmp_path / "right90.png")  # the stand-in detector finds no face
    capture = capture.model_copy(update={"right90": tmp_path / "right90.png"})
    job = run.Job(capture=capture, out_dir=tmp_path / "out")
    run._qc(job)
    list(run._landmarks(job))
    assert job.waiting == []  # without a segmenter there is no outline to pose it by
    job = run.Job(capture=capture, out_dir=tmp_path / "out")
    run._qc(job)
    job.models = dataclasses.replace(job.models, segmenter=SimpleNamespace())
    list(run._landmarks(job))
    assert job.views == ["front", "right45", "left45"]
    assert job.waiting == [("right90", None, 0.0)] and job.faceless["right90"][0] == (420, H)
    assert job.images["right90"].shape == (H, 420, 3) and job.inputs[3]["view"] == "right90"


def test_a_photo_without_landmarks_takes_the_pose_its_photo_bears_out_best(monkeypatch):
    def pose(tag, depth):
        return SimpleNamespace(
            tag=tag,
            rotation=np.eye(3),
            translation=np.array([0.0, 0.0, depth]),
            focal_px=500.0,
            center_px=(32, 32),
        )

    asked = []

    def below(job, trusted, name, seen):
        asked.append("below")
        return pose("below", 400.0)

    def side(job, trusted, name, seen):
        asked.append("side")
        return pose("side", 401.0)

    monkeypatch.setattr(run, "_from_below", below)
    monkeypatch.setattr(run, "_from_side", side)
    monkeypatch.setattr(run, "below_the_jaw", lambda vertices, masks: np.zeros(len(vertices), bool))
    scores = {"below": 0.5, "side": 0.7}
    trusted = SimpleNamespace(agreement=lambda picture, scale, camera, counted: scores[camera.tag])
    photo = np.zeros((64, 64, 3), np.uint8)
    job = SimpleNamespace(
        images={"extra_0": photo, "right90": photo},
        models=SimpleNamespace(masks={}),
        fit=SimpleNamespace(vertices_mm=np.zeros((10, 3))),
    )
    assert run._without_landmarks(job, trusted, "extra_0", None).tag == "side" and asked == ["below", "side"]
    scores["below"] = 0.9
    assert run._without_landmarks(job, trusted, "extra_0", None).tag == "below"
    asked.clear()
    assert run._without_landmarks(job, trusted, "right90", None).tag == "side" and asked == ["side"]
