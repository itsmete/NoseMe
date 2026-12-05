"""The real adapter against a stand-in `noseme_ml`: no GPU, no real ML calls, no faces.
One `assets` test runs the real `check_photos` on an invented blank image (needs assets/mediapipe)."""

import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

from noseme_api.pipeline.base import REQUIRED, SLOTS, PhotoRejectedError, ReconstructionFailedError
from noseme_api.pipeline.real import RealPipeline

INPUTS = {"front": Path("f.jpg"), "right45": Path("r.jpg"), "left45": None,
          "right90": None, "left90": None, "video": None, "extras": []}  # fmt: skip


@pytest.fixture
def ml(monkeypatch):
    """A `noseme_ml` that records its calls. The real types (pydantic only) keep the stand-in honest."""
    from noseme_ml import types

    module = ModuleType("noseme_ml")
    module.CaptureSet, module.PhotoRejected, module.ReconstructionError = (
        types.CaptureSet, types.PhotoRejected, types.ReconstructionError)  # fmt: skip
    module.calls, module.fail = [], None
    warning = types.QCWarning(code="no_face", severity="error", message="Yüz yok.")
    module.report = types.QCReport.build([], [warning])
    module.warmup = lambda: module.calls.append("warmup")
    module.check_photos = lambda capture: (module.calls.append(capture), module.report)[1]

    def reconstruct(capture, out_dir, on_progress=None):
        module.calls.append((capture, out_dir))
        on_progress("qc", 0.5)
        if module.fail:
            raise module.fail

    module.reconstruct = reconstruct
    monkeypatch.setitem(sys.modules, "noseme_ml", module)
    return module


def test_warmup_calls_noseme_ml(ml):
    RealPipeline().warmup()
    assert ml.calls == ["warmup"]


def test_check_photos_builds_a_capture_set_from_the_inputs_and_returns_the_dumped_report(ml, check_schema):
    qc = RealPipeline().check_photos(INPUTS)
    assert ml.calls[0].model_dump() == INPUTS  # empty slots stay None
    assert qc == ml.report.model_dump()
    check_schema("qc", qc)


def test_a_photo_rejected_becomes_photo_rejected_error_with_the_report(ml, tmp_path):
    ml.fail = ml.PhotoRejected(ml.report)
    with pytest.raises(PhotoRejectedError) as raised:
        RealPipeline().reconstruct(INPUTS, tmp_path / "out", lambda stage, fraction: None)
    assert raised.value.qc["ok"] is False
    assert raised.value.qc["warnings"][0]["code"] == "no_face"


def test_a_reconstruction_error_becomes_reconstruction_failed_error_with_stage_and_message(ml, tmp_path):
    ml.fail = ml.ReconstructionError("fit", "Yüz oturtulamadı.")
    with pytest.raises(ReconstructionFailedError) as raised:
        RealPipeline().reconstruct(INPUTS, tmp_path / "out", lambda stage, fraction: None)
    assert (raised.value.stage, raised.value.message) == ("fit", "Yüz oturtulamadı.")


def test_an_exception_of_on_progress_comes_out_unchanged(ml, tmp_path):
    cancel = RuntimeError("cancel")

    def on_progress(stage, fraction):
        raise cancel

    with pytest.raises(RuntimeError) as raised:
        RealPipeline().reconstruct(INPUTS, tmp_path / "out", on_progress)
    assert raised.value is cancel


def test_reconstruct_passes_the_capture_the_out_dir_and_the_callback_to_noseme_ml(ml, tmp_path):
    RealPipeline().reconstruct(INPUTS, tmp_path / "out", lambda stage, fraction: None)
    capture, out_dir = ml.calls[0]
    assert (capture.model_dump(), out_dir) == (INPUTS, tmp_path / "out")
    assert out_dir.is_dir()


@pytest.mark.assets
def test_the_real_check_photos_reports_no_face_for_a_blank_image_per_required_slot(tmp_path, check_schema):
    Image.new("RGB", (360, 480), (128, 128, 128)).save(tmp_path / "gray.jpg")  # invented, no face
    inputs = {**dict.fromkeys(SLOTS), **dict.fromkeys(REQUIRED, tmp_path / "gray.jpg")}
    qc = RealPipeline().check_photos(inputs)
    check_schema("qc", qc)
    assert qc["ok"] is False
    assert [(w["code"], w["severity"], w["view"]) for w in qc["warnings"]] == [
        ("no_face", "error", view) for view in REQUIRED
    ]
