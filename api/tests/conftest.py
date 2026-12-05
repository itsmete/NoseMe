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
    app.state.pipeline.demo_head = tmp_path / "no-demo-head.glb"  # tests never read the repo's outputs/
    with TestClient(app, raise_server_exceptions=False) as client:
        assert app.state.worker.wait_ready(5)
        yield client


@pytest.fixture
def make_job(client):
    """`make_job(state)` gives (capture_id, job_id, stub) of a new capture whose job is queued, running, done
    or failed. A queued job waits for another. The stub holds the pipeline of every state but `done` (the
    fake pipeline); the test opens it with `stub.gate.set()` at the end."""
    from test_results import start_job  # imported here: it and Stub are helpers of the test files
    from test_worker import Stub

    jobs, worker = client.app.state.jobs, client.app.state.worker

    def make(state):
        stub = Stub()
        if state == "done":
            worker.pipeline.seconds = 0  # the fake pipeline, without its pauses
        else:
            stub.gate.clear()
            stub.raises = {"front.jpg": RuntimeError("x")} if state == "failed" else {}
            worker.pipeline = stub
        if state == "queued":
            start_job(client)
            stub.reached.get(timeout=2)
        job_id = start_job(client)
        if state == "running":
            stub.reached.get(timeout=2)
        assert state not in ("done", "failed") or worker.wait_idle(10)
        assert jobs.get(job_id).status == state
        return jobs.get(job_id).capture_id, job_id, stub

    return make


@pytest.fixture
def check_schema():
    """`check_schema("api_job", body)` fails unless body fits shared/contracts/api_job.schema.json."""

    def check(name: str, body) -> None:
        Draft202012Validator(SCHEMAS[name], registry=REGISTRY).validate(body)

    return check
