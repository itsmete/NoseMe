import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "shared" / "contracts" / "fixtures"
FIXTURES = sorted(FIXTURE_DIR.glob("api_*_example.json"))


def load(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def test_there_is_one_example_for_each_of_the_six_api_schemas():
    names = {p.name.removesuffix("_example.json") for p in FIXTURES}
    assert names == {f"api_{n}" for n in ("health", "limits", "capture", "job", "error", "export")}


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.name)
def test_example_matches_its_api_schema(fixture, check_schema):
    check_schema(fixture.name.removesuffix("_example.json"), load(fixture))


def test_capture_with_a_broken_qc_report_is_rejected_so_the_ref_to_qc_is_followed(check_schema):
    capture = load(next(p for p in FIXTURES if p.name.startswith("api_capture")))
    capture["qc"]["version"] = "2.0"
    with pytest.raises(ValidationError):
        check_schema("api_capture", capture)
