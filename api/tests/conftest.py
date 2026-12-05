"""Test fixtures. Later slices use `client` and `check_schema` in every test that gets a JSON answer."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from noseme_api.app import create_app
from noseme_api.settings import Settings

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"
SCHEMAS = {p.name.split(".")[0]: json.loads(p.read_text("utf-8")) for p in CONTRACTS.glob("*.schema.json")}
# The schemas point at each other by relative `$ref` (api_capture to qc), so each is known by its `$id`.
REGISTRY = Registry().with_resources([(s["$id"], Resource.from_contents(s)) for s in SCHEMAS.values()])


@pytest.fixture
def client(tmp_path) -> TestClient:
    """The app with the fake pipeline setting, its worker started (ready) and stopped by the app's lifespan.
    A crash answers 500, as on the server, instead of raising."""
    app = create_app(Settings(pipeline="fake", data_dir=tmp_path / "data"))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert app.state.worker.wait_ready(5)
        yield client


@pytest.fixture
def check_schema():
    """`check_schema("api_job", body)` fails unless body fits shared/contracts/api_job.schema.json."""

    def check(name: str, body) -> None:
        Draft202012Validator(SCHEMAS[name], registry=REGISTRY).validate(body)

    return check
