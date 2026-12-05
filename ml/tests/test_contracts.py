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
