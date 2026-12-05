"""Every golden fixture must validate against its JSON schema (Draft 2020-12)."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
FIXTURES = sorted(p for p in (CONTRACTS / "fixtures").glob("*_example.json") if not p.name.startswith("api_"))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validator_for(name: str) -> jsonschema.Draft202012Validator:
    schema = load(CONTRACTS / f"{name}.schema.json")
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_every_ml_schema_has_an_example_fixture():
    # The HTTP schemas (api_*) belong to the backend; api/tests covers them (issue 16).
    schemas = {
        p.name.removesuffix(".schema.json")
        for p in CONTRACTS.glob("*.schema.json")
        if not p.name.startswith("api_")
    }
    examples = {p.name.removesuffix("_example.json") for p in FIXTURES}
    assert schemas == examples


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.name)
def test_example_fixture_matches_its_schema(fixture: Path):
    name = fixture.name.removesuffix("_example.json")
    validator_for(name).validate(load(fixture))


def test_fixture_with_a_wrong_version_is_rejected():
    qc = copy.deepcopy(load(CONTRACTS / "fixtures" / "qc_example.json"))
    qc["version"] = "2.0"
    with pytest.raises(jsonschema.ValidationError):
        validator_for("qc").validate(qc)


def test_an_extra_photo_with_its_measured_angle_and_its_warning_are_valid_qc():
    qc = load(CONTRACTS / "fixtures" / "qc_example.json")
    angle = {"yaw_deg": 132.0, "pitch_deg": 18.5, "roll_deg": -3.0}
    qc["photos"].append({"view": "extra", "extra_index": 0, "face_found": True, **angle})
    qc["warnings"].append(
        {"code": "extra_no_face", "severity": "warning", "view": "extra", "extra_index": 1, "message": "x"}
    )
    validator_for("qc").validate(qc)
    del qc["photos"][-1]["extra_index"]  # an extra must say which one it is
    with pytest.raises(jsonschema.ValidationError):
        validator_for("qc").validate(qc)


def test_report_lists_every_input_with_its_angle_and_why_one_was_left_out():
    report = load(CONTRACTS / "fixtures" / "report_example.json")
    angle = {"yaw_deg": -61.0, "pitch_deg": 2.0, "roll_deg": 0.5}
    report["inputs"]["items"] = [
        {"source": "front", "used": True, "yaw_deg": 0.4, "pitch_deg": -7.0, "roll_deg": 0.5},
        {"source": "extra", "extra_index": 2, "used": True, **angle},
        {"source": "video", "frame": 41, "time_s": 1.37, "used": False, "reason": "blurry", **angle},
    ]
    validator_for("report").validate(report)
    with pytest.raises(jsonschema.ValidationError):  # a reason is a code, never free text
        validator_for("report").validate(
            {
                **report,
                "inputs": {"views_used": [], "items": [{"source": "video", "used": False, "reason": "?"}]},
            }
        )
    report["inputs"]["items"][0]["slot"] = "front"  # an unknown field
    with pytest.raises(jsonschema.ValidationError):
        validator_for("report").validate(report)
