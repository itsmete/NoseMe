"""reconstruct with the real fit stage on an invented head: photo slots and the numbers in the report."""

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull
from test_qc_fakes import FakeDetector, pose_matrix, textured

from noseme_ml import CaptureSet, reconstruct
from noseme_ml.export import UVMesh
from noseme_ml.fit import Fitter
from noseme_ml.fit.init import azimuth_of
from noseme_ml.fit.synthetic import render_scene, toy_anchors, toy_head
from noseme_ml.landmarks import FaceDetection
from noseme_ml.pipeline import run
from noseme_ml.pipeline.fit import HeadFit
from noseme_ml.pipeline.models import Models

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
WIDTH = {"front": 1000, "right45": 1001, "left45": 1002}  # the stand-in detector tells photos apart by width
HEIGHT = 1333
YAW = {"front": 0.0, "right45": -43.0, "left45": 43.0}  # what QC measures: MediaPipe reads turns small


@pytest.fixture
def scene(monkeypatch):
    """Three photos of a toy head with 1 px noise, and a Fitter on that head instead of real FLAME."""
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(
        model, eyeballs, np.random.default_rng(5), azimuths=(0.0, -45.0, 45.0), noise_px=1.0, n_shape=6
    )
    fitter = Fitter(model, ids, eyeballs, toy_anchors(model, ids))
    monkeypatch.setattr(Fitter, "load", classmethod(lambda cls, device=None, assets=None: fitter))
    rng = np.random.default_rng(0)
    points = rng.normal(size=(5023, 3))
    points *= 90 / np.linalg.norm(points, axis=1, keepdims=True)
    mesh = UVMesh(
        faces=ConvexHull(points).simplices,
        uv=rng.random((5118, 2)),
        source=np.r_[np.arange(5023), np.arange(95)],
    )
    detections = {
        WIDTH[view]: FaceDetection(
            num_faces=1,
            landmarks=observation.landmarks_px,
            transform=pose_matrix(YAW[view]),
            blendshapes={"jawOpen": 0.02},
        )
        for view, observation in zip(WIDTH, scene.views, strict=True)
    }
    stand_in = Models(mesh, points, FakeDetector(detections))
    monkeypatch.setattr(run, "get_models", lambda: stand_in)
    return scene


def capture_of(tmp_path, slots: dict[str, str]) -> CaptureSet:
    """``slots`` maps a slot to the photo it holds: the view the photo really shows."""
    for slot, shows in slots.items():
        Image.fromarray(textured(WIDTH[shows], HEIGHT)).save(tmp_path / f"{slot}.png")
    return CaptureSet(**{slot: tmp_path / f"{slot}.png" for slot in slots})


@pytest.mark.parametrize("swapped", [False, True])
def test_the_real_fit_finds_every_camera_also_when_the_left_and_right_photos_are_in_each_others_slots(
    scene, tmp_path, monkeypatch, swapped
):
    fits = []
    real_fit_head = run.fit_head

    def recording(views, models):
        fits.append(real_fit_head(views, models))
        measured = fits[-1]
        return HeadFit(models.mean_head_mm, iris=measured.iris, rmse_px=measured.rmse_px, pitch_deg=1.0)

    monkeypatch.setattr(run, "fit_head", recording)
    slots = {"front": "front", "right45": "left45", "left45": "right45"} if swapped else None
    capture = capture_of(tmp_path, slots or {view: view for view in WIDTH})

    reconstruct(capture, tmp_path / "out")

    truth = [azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)]
    cameras = fits[0].cameras
    assert [c.azimuth_deg for c in cameras] == pytest.approx(truth, abs=3.0)  # right45 sees the right cheek
    assert fits[0].rmse_px.max() < 3.0  # 1 px of noise per axis gives 1.4
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert list(report["metrics"]["landmark_rmse_px"]) == ["front", "right45", "left45"]
    assert ("swapped_sides" in {w["code"] for w in report["warnings"]}) is swapped
    schema = json.loads((CONTRACTS / "report.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(report)
    assert report["metrics"]["iris"]["n_eyes"] >= 2  # the real iris scale reached report.json
