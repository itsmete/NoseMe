"""The retention sweep and its thread (docs/API.md section 3.6), on jobs of the fake pipeline."""

import json
import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from noseme_api.app import create_app
from noseme_api.jobs import now
from noseme_api.settings import Settings


def changed(hours):
    """A capture.json that says nobody changed the capture for `hours`."""
    return json.dumps({"updated_at": (now() - timedelta(hours=hours)).isoformat()})


@pytest.fixture
def make(client, make_job):
    """`make(hours)` gives the folders of a new capture and its done job. The capture is `hours` old."""

    def build(hours=0):
        capture_id, job_id, _ = make_job("done")
        data = client.app.state.settings.data_dir
        (data / "captures" / capture_id / "capture.json").write_text(changed(hours), "utf-8")
        return data / "captures" / capture_id, data / "jobs" / job_id

    return build


def test_a_capture_older_than_retention_goes_with_its_job_and_a_newer_one_stays(client, make):
    old, newer = make(hours=13), make(hours=11)  # retention_h is 12
    client.app.state.retention.sweep()
    assert not any(path.exists() for path in old) and all(path.exists() for path in newer)
    client.app.state.retention.sweep(now() + timedelta(hours=2))  # a later clock: now the newer one is old
    assert not any(path.exists() for path in newer)


def test_a_job_whose_capture_folder_is_gone_is_deleted_and_a_job_of_an_existing_capture_stays(client, make):
    _, job = make()
    orphan = client.app.state.jobs.create("A" * 22)  # as after a crash: its capture is not on disk
    client.app.state.retention.sweep()
    assert not orphan.out_dir.parent.exists() and job.exists()


@pytest.mark.parametrize("text", ["{not json", "{}", '{"updated_at": "x"}', '{"updated_at": "2020-01-01"}'])
def test_an_unreadable_capture_json_is_skipped_and_the_sweep_goes_on(client, make, text):
    old, (broken, _) = make(hours=13), make(hours=13)
    (broken / "capture.json").write_text(text, "utf-8")  # no JSON, no time, a bad time, no offset
    client.app.state.retention.sweep()
    assert not any(path.exists() for path in old) and broken.exists()


def test_the_loop_waits_the_interval_and_sweeps_until_stopped(client, monkeypatch):
    retention, seen = client.app.state.retention, []
    monkeypatch.setattr(retention, "sweep", lambda: seen.append("sweep"))
    monkeypatch.setattr(retention._stop, "wait", lambda seconds: seen.append(seconds) or len(seen) > 4)
    retention._loop()
    assert seen == [600, "sweep", 600, "sweep", 600]  # 10 minutes, written out again on purpose


def test_the_app_sweeps_at_start_and_its_thread_stops_with_it_at_once(tmp_path):
    old = tmp_path / "captures" / ("A" * 22)
    old.mkdir(parents=True)
    (old / "capture.json").write_text(changed(48), "utf-8")
    app = create_app(Settings(pipeline="fake", data_dir=tmp_path))
    app.state.pipeline.demo_head = tmp_path / "no-demo-head.glb"  # tests never read the repo's outputs/
    with TestClient(app):
        thread = app.state.retention._thread
        assert thread.is_alive() and not old.exists()  # the start did a sweep
        left = time.perf_counter()
    assert not thread.is_alive() and time.perf_counter() - left < 2  # not the 10 minutes of the interval
