"""The shared types: the QC models match ``qc.schema.json`` and the errors carry what the API reads."""

import json
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from noseme_ml import CaptureSet, PhotoRejected, QCReport, ReconstructionError
from noseme_ml.types import QCPhoto, QCWarning

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
SCHEMA = json.loads((CONTRACTS / "qc.schema.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((CONTRACTS / "fixtures" / "qc_example.json").read_text(encoding="utf-8"))


def validate(data: dict) -> None:
    jsonschema.Draft202012Validator(SCHEMA).validate(data)


def test_golden_fixture_round_trips_through_the_models_unchanged():
    assert QCReport.model_validate(FIXTURE).model_dump() == FIXTURE


def test_dump_leaves_out_none_fields_so_it_validates_against_the_schema():
    report = QCReport.build(
        photos=[QCPhoto(view="front", face_found=False)],
        warnings=[
            QCWarning(code="no_face", severity="error", view="front", message="Bu fotoğrafta yüz bulunamadı.")
        ],
    )
    dumped = report.model_dump()
    assert dumped["photos"] == [{"view": "front", "face_found": False}]
    assert "params" not in dumped["warnings"][0]
    validate(dumped)
    validate(json.loads(report.model_dump_json()))


def test_ok_is_false_exactly_when_a_warning_is_an_error():
    info = QCWarning(code="swapped_sides", severity="info", message="x")
    error = QCWarning(code="missing_photo", severity="error", view="front", message="x")
    assert QCReport.build([], [info]).ok is True
    assert QCReport.build([], [info, error]).ok is False
    with pytest.raises(ValidationError):
        QCReport(ok=True, photos=[], warnings=[error])
    with pytest.raises(ValidationError):
        QCReport(ok=False, photos=[], warnings=[info])


def test_unknown_codes_views_and_fields_are_rejected():
    with pytest.raises(ValidationError):
        QCWarning(code="not_a_code", severity="error", message="x")
    with pytest.raises(ValidationError):
        QCPhoto(view="back", face_found=True)
    with pytest.raises(ValidationError):
        QCPhoto(view="front", face_found=True, extra=1)


def test_nan_is_not_a_json_number_and_is_rejected():
    with pytest.raises(ValidationError):
        QCPhoto(view="front", face_found=True, yaw_deg=float("nan"))


def test_capture_set_has_six_empty_slots_by_default_and_reads_strings_as_paths():
    slots = {"front", "right45", "left45", "right90", "left90", "video"}
    assert CaptureSet().model_dump() == {**dict.fromkeys(slots), "extras": []}
    capture = CaptureSet(front="a/front.jpg")
    assert capture.front == Path("a/front.jpg")
    assert capture.photos() == {
        "front": Path("a/front.jpg"),
        "right45": None,
        "left45": None,
        "right90": None,
        "left90": None,
    }
    with pytest.raises(ValidationError):
        CaptureSet(back="x.jpg")


def test_extras_are_optional_and_a_capture_without_them_loads_as_before():
    old = CaptureSet.model_validate({"front": "a.jpg", "right45": "b.jpg", "left45": "c.jpg"})
    assert old.extras == [] and len(old.photos()) == 5
    assert CaptureSet(front="a.jpg", extras=["x.jpg", "y.png"]).extras == [Path("x.jpg"), Path("y.png")]


def test_an_extra_photo_and_its_warning_dump_into_valid_qc_json():
    photo = QCPhoto(view="extra", extra_index=3, face_found=True, yaw_deg=140.0, pitch_deg=12.0, roll_deg=1.0)
    warning = QCWarning(code="extra_duplicate", severity="warning", view="extra", extra_index=3, message="x")
    report = QCReport.build([photo], [warning])
    assert report.ok  # an extra never blocks the capture
    validate(report.model_dump())


def test_photo_rejected_carries_the_report_and_shows_the_error_messages_only():
    report = QCReport.build(
        [],
        [
            QCWarning(code="blurry", severity="warning", message="Fotoğraf bulanık."),
            QCWarning(
                code="no_face", severity="error", view="front", message="Bu fotoğrafta yüz bulunamadı."
            ),
        ],
    )
    error = PhotoRejected(report)
    assert error.qc_report is report
    assert str(error) == "Bu fotoğrafta yüz bulunamadı."


def test_reconstruction_error_keeps_stage_and_message():
    error = ReconstructionError("fit", "Yüz modeli oturtulamadı.")
    assert (error.stage, error.message, str(error)) == (
        "fit",
        "Yüz modeli oturtulamadı.",
        "Yüz modeli oturtulamadı.",
    )
