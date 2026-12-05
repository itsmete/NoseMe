import logging
import re
import subprocess
import sys
import threading

from fastapi.testclient import TestClient

from noseme_api.app import create_app
from noseme_api.settings import Settings


def test_healthz_answers_ok_with_an_empty_queue(client, check_schema):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "api_version": "1.0",
        "pipeline": "fake",
        "ready": True,
        "queue": {"running": 0, "waiting": 0},
    }
    check_schema("api_health", response.json())


def test_healthz_still_answers_200_with_ready_false_while_warmup_runs_then_true(tmp_path, check_schema):
    gate = threading.Event()
    app = create_app(Settings(pipeline="fake", data_dir=tmp_path / "data"))
    app.state.pipeline.demo_head = tmp_path / "no-demo-head.glb"  # tests never read the repo's outputs/
    app.state.worker.pipeline.warmup = gate.wait  # the models "load" until the gate opens
    with TestClient(app) as client:
        response = client.get("/healthz")
        assert (response.status_code, response.json()["ready"]) == (200, False)
        check_schema("api_health", response.json())
        gate.set()
        assert app.state.worker.wait_ready(5) and client.get("/healthz").json()["ready"] is True


def test_healthz_shows_the_queue_of_the_worker(client, monkeypatch):
    monkeypatch.setattr(client.app.state.worker, "counts", lambda: {"running": 1, "waiting": 3})
    assert client.get("/healthz").json()["queue"] == {"running": 1, "waiting": 3}


def test_limits_default_to_the_numbers_of_the_contract(client, check_schema):
    response = client.get("/api/v1/limits")
    assert response.status_code == 200
    # 20 MB = 20 * 1,048,576 = 20,971,520 bytes. 100 MB = 100 * 1,048,576 = 104,857,600 bytes.
    assert response.json() == {
        "photo": {"max_bytes": 20971520, "types": ["image/jpeg", "image/png", "image/heic"]},
        "video": {"max_bytes": 104857600, "max_seconds": 15, "types": ["video/mp4", "video/quicktime"]},
        "job_timeout_s": 600,
        "poll_ms": 500,
    }
    check_schema("api_limits", response.json())


def test_limits_follow_the_settings(client, check_schema):
    small = {"photo_max_mb": 1, "video_max_mb": 3, "video_max_s": 7, "job_timeout_s": 90, "poll_ms": 250}
    client.app.state.settings = client.app.state.settings.model_copy(update=small)
    body = client.get("/api/v1/limits").json()
    # 1 MB = 1,048,576 bytes. 3 MB = 3 * 1,048,576 = 3,145,728 bytes.
    assert (body["photo"]["max_bytes"], body["video"]["max_bytes"]) == (1048576, 3145728)
    assert (body["video"]["max_seconds"], body["job_timeout_s"], body["poll_ms"]) == (7, 90, 250)
    check_schema("api_limits", body)


def test_each_request_logs_one_line_with_method_path_status_and_ms_but_no_query(client, caplog):
    with caplog.at_level(logging.INFO, logger="noseme_api.access"):
        client.get("/healthz?name=secret")
    lines = [r.getMessage() for r in caplog.records if r.name == "noseme_api.access"]
    assert len(lines) == 1
    assert re.fullmatch(r"GET /healthz 200 \d+ ms", lines[0])  # not "?name=secret"


def test_start_imports_neither_noseme_ml_nor_torch():
    code = (
        "import sys; from noseme_api.app import create_app; from noseme_api.settings import Settings; "
        "import noseme_api.__main__; create_app(Settings()); "
        "sys.exit('noseme_ml' in sys.modules or 'torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
