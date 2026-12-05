import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_worker import Stub

from noseme_api.pipeline.base import REQUIRED

JPEG = b"\xff\xd8\xff\xe0"
NOT_READY = "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin."
ACTIVE = "Bu fotoğraflar için model zaten hazırlanıyor."


@pytest.fixture
def stub(client):
    """The worker's pipeline, held: a job runs stages qc and fit, then waits until the test sets `gate`."""
    stub = Stub()
    stub.gate.clear()
    client.app.state.worker.pipeline = stub  # the worker keeps its own reference to the pipeline
    yield stub
    stub.gate.set()  # before the app stops, so stopping is quick


def put(client, capture_id, slot="front"):
    files = {"file": ("photo.jpg", JPEG, "image/jpeg")}
    return client.put(f"/api/v1/captures/{capture_id}/inputs/{slot}", files=files)


def post_extra(client, capture_id):
    return client.post(f"/api/v1/captures/{capture_id}/extras", files={"file": ("x.jpg", JPEG, "image/jpeg")})


def post_job(client, capture_id):
    return client.post(f"/api/v1/captures/{capture_id}/jobs")


@pytest.fixture
def ready_capture(client):
    """A new ready capture each call: three photos, and the fake pipeline's QC finds no error."""

    def make():
        capture_id = client.post("/api/v1/captures").json()["id"]
        assert all(put(client, capture_id, slot).status_code == 200 for slot in REQUIRED)
        return capture_id

    return make


def error(response):
    """(HTTP status, code) of an error answer."""
    return response.status_code, response.json()["error"]["code"]


def jobs_on_disk(client):
    return len(list((client.app.state.settings.data_dir / "jobs").glob("*/job.json")))


def test_post_answers_202_with_a_job_and_the_capture_keeps_its_id(client, check_schema, ready_capture, stub):
    capture_id = ready_capture()
    response = post_job(client, capture_id)
    assert response.status_code == 202
    check_schema("api_job", response.json())
    job = response.json()
    assert job["capture_id"] == capture_id and job["status"] in ("queued", "running")
    assert client.get(f"/api/v1/captures/{capture_id}").json()["job_id"] == job["id"]


def test_post_errors_come_in_order_unknown_capture_then_not_ready_then_job_active(
    client, check_schema, ready_capture, stub
):
    unknown = post_job(client, "A" * 22)
    one_photo = client.post("/api/v1/captures").json()["id"]
    put(client, one_photo)
    first = ready_capture()
    job_id = post_job(client, first).json()["id"]
    answers = [unknown, post_job(client, one_photo), post_job(client, first)]
    assert [error(a) for a in answers] == [(404, "not_found"), (409, "not_ready"), (409, "job_active")]
    assert answers[1].json()["error"]["message"] == NOT_READY
    expected = {"code": "job_active", "message": ACTIVE, "params": {"job_id": job_id}}
    assert answers[2].json()["error"] == expected
    for answer in answers:
        check_schema("api_error", answer.json())


def test_two_requests_at_once_make_one_job_for_the_capture(client, ready_capture, stub):
    capture_id = ready_capture()
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: post_job(client, capture_id), range(4)))
    assert sorted(a.status_code for a in answers) == [202, 409, 409, 409]
    assert jobs_on_disk(client) == 1


def test_a_full_queue_gives_429_with_retry_after_and_no_job(client, check_schema, ready_capture, stub):
    worker = client.app.state.worker
    worker.settings = worker.settings.model_copy(update={"queue_max": 0})  # nobody may wait
    assert post_job(client, ready_capture()).status_code == 202
    stub.reached.get(timeout=2)  # the first job runs
    second = ready_capture()
    response = post_job(client, second)
    assert (error(response), response.headers["Retry-After"]) == ((429, "queue_full"), "30")
    check_schema("api_error", response.json())
    assert (jobs_on_disk(client), client.get(f"/api/v1/captures/{second}").json()["job_id"]) == (1, None)


def test_get_follows_a_job_from_queued_to_running_to_done(client, check_schema, ready_capture, stub):
    first, second = ready_capture(), ready_capture()
    a = post_job(client, first).json()["id"]
    stub.reached.get(timeout=2)
    b = post_job(client, second).json()["id"]
    waiting = client.get(f"/api/v1/jobs/{b}").json()
    running = client.get(f"/api/v1/jobs/{a}").json()
    assert (waiting["status"], waiting["queue_position"]) == ("queued", 1)
    assert waiting["message"] == "Sırada bekliyor. Sıranız: 1."
    # stage fit at 0.4: 0.05 + 0.05 + 0.35 * 0.4 = 0.24
    assert (running["status"], running["stage"], running["progress"]) == ("running", "fit", 0.24)
    assert (running["queue_position"], running["message"]) == (0, "Kafa modeli oturtuluyor")
    stub.gate.set()
    assert client.app.state.worker.wait_idle(5)
    done = client.get(f"/api/v1/jobs/{b}").json()
    assert (done["status"], done["progress"], done["message"]) == ("done", 1.0, "Model hazır.")
    for body in (waiting, running, done):
        check_schema("api_job", body)


def test_with_the_fake_pipeline_a_job_ends_done_with_its_eight_file_urls(client, check_schema, ready_capture):
    client.app.state.worker.pipeline.seconds = 0  # the fake pipeline, without its pauses
    job_id = post_job(client, ready_capture()).json()["id"]
    assert client.app.state.worker.wait_idle(10)
    body = client.get(f"/api/v1/jobs/{job_id}").json()
    check_schema("api_job", body)
    assert (body["status"], len(body["files"])) == ("done", 8)
    assert body["files"]["head.glb"] == f"/api/v1/jobs/{job_id}/files/head.glb"


@pytest.mark.parametrize("job_id", ["A" * 22, "short", "..%2F..%2Fetc"])
def test_an_unknown_or_malformed_job_id_answers_404(client, check_schema, job_id):
    response = client.get(f"/api/v1/jobs/{job_id}")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "not_found")
    check_schema("api_error", response.json())


def test_inputs_are_locked_while_the_job_is_active_and_free_again_after_it_ends(client, ready_capture, stub):
    capture_id = ready_capture()
    job_id = post_job(client, capture_id).json()["id"]
    delete = client.delete(f"/api/v1/captures/{capture_id}/inputs/front")
    drop = client.delete(f"/api/v1/captures/{capture_id}/extras/{'A' * 22}")  # job_active before not_found
    for answer in (put(client, capture_id, "right90"), delete, post_extra(client, capture_id), drop):
        assert (error(answer), answer.json()["error"]["params"]) == ((409, "job_active"), {"job_id": job_id})
    stub.gate.set()
    assert client.app.state.worker.wait_idle(5)
    assert put(client, capture_id, "right90").status_code == 200  # the job is done: inputs change again
    newest = post_job(client, capture_id)  # and a new job can start
    assert newest.status_code == 202
    assert client.get(f"/api/v1/captures/{capture_id}").json()["job_id"] == newest.json()["id"]


def test_a_job_gets_every_extra_in_the_order_of_the_capture(client, ready_capture, stub, monkeypatch):
    worker, capture_id, given = client.app.state.worker, ready_capture(), []
    ids = [post_extra(client, capture_id).headers["Location"].rsplit("/", 1)[1] for _ in range(3)]
    assert client.delete(f"/api/v1/captures/{capture_id}/extras/{ids[1]}").status_code == 200
    submit = worker.submit

    def keep(job_id, inputs):
        given.append(inputs)
        submit(job_id, inputs)

    monkeypatch.setattr(worker, "submit", keep)
    assert post_job(client, capture_id).status_code == 202
    assert [path.name for path in given[0]["extras"]] == [f"{ids[0]}.jpg", f"{ids[2]}.jpg"]


def test_an_input_cannot_change_while_a_job_is_starting(client, ready_capture, stub, monkeypatch):
    worker, capture_id = client.app.state.worker, ready_capture()
    inside, release, submit = threading.Event(), threading.Event(), worker.submit

    def slow_submit(job_id, inputs):  # the POST is in the middle of starting its job
        inside.set()
        assert release.wait(2)
        submit(job_id, inputs)

    monkeypatch.setattr(worker, "submit", slow_submit)
    with ThreadPoolExecutor(2) as pool:
        posted = pool.submit(post_job, client, capture_id)
        assert inside.wait(2)
        changed = pool.submit(put, client, capture_id, "right90")
        time.sleep(0.1)
        assert not changed.done()  # it waits for the POST instead of changing an input of a starting job
        release.set()
        assert (posted.result().status_code, changed.result().status_code) == (202, 409)


def test_get_answers_404_for_a_running_job_with_a_cancel_asked_before_it_stops(client, ready_capture, stub):
    job_id = post_job(client, ready_capture()).json()["id"]
    stub.reached.get(timeout=2)
    client.app.state.worker.cancel(job_id)
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404  # the pipeline has not stopped yet
    assert client.app.state.worker.counts()["running"] == 1
    stub.gate.set()
    assert client.app.state.worker.wait_idle(5)
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404  # and gone for good
