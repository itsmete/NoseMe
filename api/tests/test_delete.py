"""DELETE /api/v1/captures/{id} (docs/API.md section 3.6): a capture, its jobs and their files are gone."""

from types import SimpleNamespace

import pytest
from test_job_routes import error, post_job, put
from test_results import body, export, file_url

from noseme_api.cleanup import delete_capture
from noseme_api.routes import captures

NOT_FOUND = (404, "not_found")


@pytest.mark.parametrize("state", ["queued", "running", "done", "failed"])
def test_delete_answers_204_then_404_for_capture_job_file_and_export(client, make_job, state):
    capture_id, job_id, stub = make_job(state)
    worker, data = client.app.state.worker, client.app.state.settings.data_dir
    answer = client.delete(f"/api/v1/captures/{capture_id}")
    assert (answer.status_code, answer.content) == (204, b"")
    gone = [client.get(f"/api/v1/captures/{capture_id}"), client.get(f"/api/v1/jobs/{job_id}"),
            client.get(file_url(job_id)), export(client, job_id, body())]  # fmt: skip
    assert [error(a) for a in gone] == [NOT_FOUND] * 4 and worker.counts()["waiting"] == 0
    stub.gate.set()  # a running job answered 404 at once; its pipeline stops, then the worker deletes it
    assert worker.wait_idle(10)
    assert not (data / "captures" / capture_id).exists() and not (data / "jobs" / job_id).exists()


def test_both_jobs_of_one_capture_are_deleted(client, make_job):
    capture_id, first, _ = make_job("done")
    second = post_job(client, capture_id).json()["id"]  # a done job does not block the next one
    assert client.app.state.worker.wait_idle(10)
    assert client.delete(f"/api/v1/captures/{capture_id}").status_code == 204
    assert [error(client.get(f"/api/v1/jobs/{job_id}")) for job_id in (first, second)] == [NOT_FOUND] * 2
    assert list((client.app.state.settings.data_dir / "jobs").iterdir()) == []


@pytest.mark.parametrize("capture_id", ["A" * 22, "A" * 21 + "."])  # unknown, malformed
def test_an_unknown_or_malformed_id_answers_404(client, check_schema, capture_id):
    answer = client.delete(f"/api/v1/captures/{capture_id}")
    assert error(answer) == NOT_FOUND
    check_schema("api_error", answer.json())


@pytest.mark.parametrize("at", [1, 2], ids=["before the part file", "while it is written"])
def test_an_upload_to_a_capture_deleted_meanwhile_answers_404_and_leaves_no_part(client, monkeypatch, at):
    state, real = client.app.state, captures.receive
    capture_id = client.post("/api/v1/captures").json()["id"]

    def racing(source, *rest):  # the capture is deleted while `source` is read for the `at`-th time
        reads = []

        def read(size):
            reads.append(size)
            if len(reads) == at:
                delete_capture(state.store, state.jobs, state.worker, capture_id)
            return source.read(size)

        return real(SimpleNamespace(read=read), *rest)

    monkeypatch.setattr(captures, "receive", racing)
    assert error(put(client, capture_id)) == NOT_FOUND
    assert list(state.settings.data_dir.rglob("*.part")) == []
