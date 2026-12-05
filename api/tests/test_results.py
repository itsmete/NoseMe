"""The result endpoints (docs/API.md sections 3.4 and 3.5), on jobs of the fake pipeline."""

import io
import json
import re
import zipfile

import pytest
from test_job_routes import error, post_job, put
from test_worker import Stub

from noseme_api.pipeline.base import REQUIRED

JSON = "application/json"
TYPES = {  # section 3.4, written out again on purpose
    "head.glb": "model/gltf-binary",
    "head.obj": "text/plain",
    "head.mtl": "text/plain",
    "texture.png": "image/png",
    **dict.fromkeys(["tools.json", "landmarks.json", "views.json", "report.json"], JSON),
}
STAMP = re.compile(r'attachment; filename="noseme-\d{8}-\d{6}\.zip"')
NOT_FOUND, NOT_DONE = (404, "not_found"), (409, "job_not_done")


def change(value, unit="mm", tool="dorsal_hump"):  # the tools of the fake head: mock/make_demo.py
    return {"id": tool, "value": value, "unit": unit}


CHANGES = {
    "version": "1.0",
    "model": "head.glb",
    "tools_version": "1.0",
    "created_at": "2026-12-06T12:41:00+03:00",
    "changes": [change(-2.0), change(5, "deg", "tip_rotation")],
    "measurements_before": {"nose_length_mm": 48.5},
}


def body(*changes, fmt="glb"):
    return {"format": fmt, "changes": CHANGES | {"changes": list(changes)}}


def file_url(job_id, name="head.glb"):
    return f"/api/v1/jobs/{job_id}/files/{name}"


def export(client, job_id, request):
    # `content`, not `json=`, so that a NaN reaches the server as the text NaN
    headers = {"content-type": JSON}
    return client.post(f"/api/v1/jobs/{job_id}/export", content=json.dumps(request), headers=headers)


def start_job(client):
    capture_id = client.post("/api/v1/captures").json()["id"]
    for slot in REQUIRED:
        put(client, capture_id, slot)
    return post_job(client, capture_id).json()["id"]


@pytest.fixture
def done(client):
    """A done job of the fake pipeline: its id and the folder of its files."""
    client.app.state.worker.pipeline.seconds = 0  # the fake pipeline, without its pauses
    job_id = start_job(client)
    assert client.app.state.worker.wait_idle(10)
    return job_id, client.app.state.jobs.get(job_id).out_dir


@pytest.fixture
def running(client):
    """The id of a running job: its pipeline waits until the test ends."""
    stub = Stub()
    stub.gate.clear()
    client.app.state.worker.pipeline = stub
    job_id = start_job(client)
    stub.reached.get(timeout=2)
    yield job_id
    stub.gate.set()  # before the app stops, so stopping is quick


def test_each_of_the_eight_files_has_its_bytes_content_type_and_no_store(client, done):
    job_id, out = done
    for name, mime in TYPES.items():
        response = client.get(file_url(job_id, name))
        assert response.status_code == 200
        assert response.headers["content-type"].split(";")[0] == mime, name
        assert response.headers["cache-control"] == "no-store"
        assert response.content == (out / name).read_bytes()


@pytest.mark.parametrize("state", ["queued", "failed"])
def test_a_job_not_done_answers_409_for_a_file_and_for_an_export(client, check_schema, state):
    jobs = client.app.state.jobs
    job_id = jobs.create("A" * 22).id  # no worker involved: the job is only stored
    if state == "failed":
        jobs.fail(job_id, {"code": "internal", "stage": None, "message": "x"})
    answers = [client.get(file_url(job_id)), export(client, job_id, body())]
    assert [error(a) for a in answers] == [NOT_DONE] * 2
    check_schema("api_error", answers[0].json())


def test_a_running_job_answers_409_and_one_with_its_cancel_asked_answers_404(client, check_schema, running):
    assert error(client.get(file_url(running))) == NOT_DONE
    client.app.state.worker.cancel(running)  # it runs on until its next progress report
    answers = [client.get(file_url(running)), export(client, running, body())]
    assert [error(a) for a in answers] == [NOT_FOUND] * 2
    check_schema("api_error", answers[0].json())


@pytest.mark.parametrize("job_id", ["A" * 22, "short"])
def test_an_unknown_job_answers_404_before_its_body_is_judged(client, check_schema, job_id):
    answers = [client.get(file_url(job_id)), export(client, job_id, {"format": "zip"})]
    assert [error(a) for a in answers] == [NOT_FOUND] * 2
    check_schema("api_error", answers[1].json())


@pytest.mark.parametrize("name", ["head.fbx", "job.json", "HEAD.GLB"])
def test_a_name_outside_the_eight_answers_404(client, check_schema, done, name):
    answer = client.get(file_url(done[0], name))
    assert error(answer) == NOT_FOUND
    check_schema("api_error", answer.json())


def test_a_file_missing_on_disk_answers_404_and_only_the_exports_that_need_it(client, check_schema, done):
    job_id, out = done
    (out / "texture.png").unlink()
    assert error(client.get(file_url(job_id, "texture.png"))) == NOT_FOUND
    assert error(export(client, job_id, body(fmt="obj"))) == NOT_FOUND  # the obj zip holds the texture
    assert export(client, job_id, body(fmt="glb")).status_code == 200  # the glb zip does not
    (out / "tools.json").unlink()  # nothing left to check the changes against
    answer = export(client, job_id, body(fmt="glb"))
    assert error(answer) == NOT_FOUND
    check_schema("api_error", answer.json())


@pytest.mark.parametrize("fmt", ["glb", "obj"])
def test_export_zips_the_unedited_model_and_the_request_changes_and_keeps_no_copy(client, done, fmt):
    job_id, out = done
    names = {"glb": ["head.glb"], "obj": ["head.obj", "head.mtl", "texture.png"]}[fmt]
    before = sorted(client.app.state.settings.data_dir.rglob("*"))
    response = export(client, job_id, {"format": fmt, "changes": CHANGES})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["cache-control"] == "no-store"
    assert STAMP.fullmatch(response.headers["content-disposition"])
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.namelist() == [*names, "changes.json"]
        assert json.loads(archive.read("changes.json")) == CHANGES
        assert all(archive.read(name) == (out / name).read_bytes() for name in names)
    assert sorted(client.app.state.settings.data_dir.rglob("*")) == before


def test_a_value_at_its_min_or_max_and_an_empty_list_are_valid(client, done):
    for request in (body(change(-4), change(2)), body()):  # dorsal_hump goes from -4 to 2
        assert export(client, done[0], request).status_code == 200


INVALID = {  # name: (request, a part of the `detail`)
    "version": ({"format": "glb", "changes": CHANGES | {"version": "2.0"}}, "$.version"),
    "no_changes": ({"format": "glb"}, "None is not of type 'object'"),
    "id_not_in_the_schema": (body(change(0, tool="nose_job")), "$.changes[0].id"),
    "id_not_in_this_tools_json": (body(change(0, tool="alar_flare")), "alar_flare is not a tool"),
    "wrong_unit": (body(change(0, "deg")), "dorsal_hump is in mm, not deg"),
    "above_max": (body(change(2.5)), "dorsal_hump must be from -4 to 2"),
    "below_min": (body(change(-4.5)), "dorsal_hump must be from -4 to 2"),
    "not_a_number": (body(change(float("nan"))), "dorsal_hump must be from -4 to 2"),
    "second_change": (body(change(0), change(99, "deg", "tip_rotation")), "$.changes[1]: tip_rotation"),
}


@pytest.mark.parametrize("case", INVALID)
def test_changes_that_break_the_schema_or_the_tools_answer_422_invalid_changes(
    client, check_schema, done, case
):
    request, part = INVALID[case]
    answer = export(client, done[0], request)
    assert error(answer) == (422, "invalid_changes")
    assert part in answer.json()["error"]["params"]["detail"]
    check_schema("api_error", answer.json())


@pytest.mark.parametrize("extra", [{"format": "zip"}, {"format": None}, {"more": 1}])
def test_a_bad_format_or_an_extra_field_answers_422_invalid_request(client, check_schema, done, extra):
    answer = export(client, done[0], {"format": "glb", "changes": CHANGES} | extra)
    assert error(answer) == (422, "invalid_request")
    check_schema("api_error", answer.json())
