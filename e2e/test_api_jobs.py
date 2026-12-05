"""docs/API.md 3.3 job, 3.6 delete, and the job errors of section 4."""

import os
import time
from pathlib import Path

import pytest
from conftest import check_error, check_schema, picture


def test_job_runs_to_done_and_progress_never_goes_down(api):
    capture = api.ready_capture()
    job = api.start_job(capture["id"])
    assert job["capture_id"] == capture["id"]
    assert api.http.get(f"/api/v1/captures/{capture['id']}").json()["job_id"] == job["id"]
    seen = [job, *api.wait_job(job["id"])]
    for answer in seen:
        check_schema(answer, "api_job")  # also: stage is a valid stage id or null
        assert (answer["queue_position"] == 0) == (answer["status"] != "queued")
    assert [a["progress"] for a in seen] == sorted(a["progress"] for a in seen)
    assert (seen[-1]["status"], seen[-1]["message"], seen[-1]["error"]) == ("done", "Model hazır.", None)


def test_changes_answer_job_active_while_a_job_runs(api):
    cid = api.ready_capture()["id"]
    job = api.start_job(cid)
    for response in (
        api.put(cid, "right90", picture()),
        api.http.delete(f"/api/v1/captures/{cid}/inputs/front"),
        api.http.post(f"/api/v1/captures/{cid}/jobs"),
    ):
        assert check_error(response, 409, "job_active")["params"]["job_id"] == job["id"]
    api.wait_job(job["id"])
    assert api.put(cid, "right90", picture()).status_code == 200


def test_two_jobs_at_once_wait_in_order_and_both_finish(api):
    first, second = (api.start_job(api.ready_capture()["id"]) for _ in range(2))
    now = api.http.get(f"/api/v1/jobs/{second['id']}").json()
    expected = ["queued", 1, "Sırada bekliyor. Sıranız: 1."]
    assert [now["status"], now["queue_position"], now["message"]] == expected
    assert api.wait_job(first["id"])[-1]["status"] == api.wait_job(second["id"])[-1]["status"] == "done"


def test_a_job_over_the_time_limit_fails_with_timeout(start_api):
    slow = start_api(NOSEME_JOB_TIMEOUT_S="1", NOSEME_FAKE_SECONDS="10")
    last = slow.wait_job(slow.start_job(slow.ready_capture()["id"])["id"], limit_s=15)[-1]
    check_schema(last, "api_job")
    assert (last["status"], last["error"]["code"], last["files"]) == ("failed", "timeout", None)


def test_queue_full_with_retry_after_when_jobs_or_captures_are_too_many(start_api):
    busy = start_api(NOSEME_QUEUE_MAX="1", NOSEME_CAPTURES_MAX="4", NOSEME_FAKE_SECONDS="10")
    cids = [busy.ready_capture()["id"] for _ in range(3)]
    busy.start_job(cids[0])  # running
    time.sleep(0.3)
    busy.start_job(cids[1])  # waiting: the queue is full now
    busy.capture()  # the fourth capture: the store is full now
    for response in (busy.http.post(f"/api/v1/captures/{cids[2]}/jobs"), busy.http.post("/api/v1/captures")):
        check_error(response, 429, "queue_full")
        assert int(response.headers["Retry-After"]) > 0


def test_delete_capture_removes_it_and_its_job(api):
    job = api.done_job()
    cid = job["capture_id"]
    assert api.http.delete(f"/api/v1/captures/{cid}").status_code == 204
    for path in (f"/api/v1/captures/{cid}", f"/api/v1/jobs/{job['id']}", job["files"]["head.glb"]):
        check_error(api.http.get(path), 404, "not_found")


@pytest.mark.gpu
@pytest.mark.assets
def test_real_pipeline_makes_a_head_from_flame_renders(start_api):
    """NOSEME_E2E_PHOTOS: a folder of FLAME renders named <slot>.<ext> (front, right45, left45, ...)."""
    if not os.environ.get("NOSEME_E2E_PHOTOS"):
        pytest.skip("set NOSEME_E2E_PHOTOS to a folder of FLAME renders")
    real = start_api(NOSEME_PIPELINE="real")
    cid = real.capture()["id"]
    for path in sorted(Path(os.environ["NOSEME_E2E_PHOTOS"]).iterdir()):
        assert real.put(cid, path.stem, path.read_bytes(), name=path.name).status_code == 200, path.name
    last = real.wait_job(real.start_job(cid)["id"], limit_s=700)[-1]
    assert last["status"] == "done", last
    assert all(real.http.get(url).status_code == 200 for url in last["files"].values())
