"""The door check (guard.py), one lock per capture, and an upload racing a delete. Invented bytes only."""

import asyncio
import gc
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from starlette.requests import Request
from test_captures import JPEG, MB, limit, put

from noseme_api.errors import ApiError
from noseme_api.guard import OVERHEAD, guard_upload
from noseme_api.pipeline.base import REQUIRED
from noseme_api.routes.captures import receive

PHOTO = JPEG + bytes(100)
UNKNOWN = "/api/v1/captures/" + "A" * 22 + "/inputs/"  # no such capture: the door asks no one


def new_capture(client):
    return client.post("/api/v1/captures").json()["id"]


def scope(method, path, headers, **extra):
    return {"type": "http", "method": method, "path": path, "query_string": b"", "scheme": "http",
            "headers": [(k.encode(), str(v).encode()) for k, v in headers.items()], **extra}  # fmt: skip


async def call(app, method, path, headers, body=(), pause=None):
    """A hand-made request into the app: `body` comes in parts, `pause` is awaited before the second."""
    sent, reads, parts = [], [], list(body)

    async def receive():
        reads.append(1)
        if len(reads) == 2 and pause:
            await pause()
        if not parts:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": parts.pop(0), "more_body": bool(parts)}

    async def send(message):
        sent.append(message)

    await app(scope(method, path, headers, raw_path=path.encode(), root_path=""), receive, send)
    return sent[0]["status"], json.loads(b"".join(m.get("body", b"") for m in sent[1:])), len(reads)


class SlowQC:
    """`check_photos` where the QC of capture `held` waits for `release`; `calls` lists every QC begun."""

    def __init__(self, real):
        self.real, self.held, self.calls = real, None, []
        self.inside, self.release = threading.Event(), threading.Event()

    def check_photos(self, inputs):
        capture_id = next(path for path in inputs.values() if path).parent.parent.name
        self.calls.append(capture_id)
        if capture_id == self.held:
            self.inside.set()
            assert self.release.wait(5)
        return self.real.check_photos(inputs)


@pytest.fixture
def pool():
    with ThreadPoolExecutor(4) as pool:
        yield pool


@pytest.fixture
def slow(client, pool):
    """`pool` is an argument so it ends after this: the gate opens before the pool waits for its threads."""
    pipeline = client.app.state.pipeline = SlowQC(client.app.state.pipeline)
    yield pipeline
    pipeline.release.set()


@pytest.mark.parametrize(("slot", "max_mb"), [("front", 1), ("video", 2)])
def test_a_length_over_the_limit_answers_413_before_any_body_is_read(client, check_schema, slot, max_mb):
    limit(client, photo_max_mb=1, video_max_mb=2)
    headers = {"content-length": max_mb * MB + OVERHEAD + 1}
    status, body, reads = asyncio.run(call(client.app, "PUT", UNKNOWN + slot, headers))
    error = body["error"]
    assert (status, error["code"], error["params"]) == (413, "file_too_large", {"max_mb": max_mb})
    check_schema("api_error", body)
    assert reads == 0  # `receive` is how the app reads the body


@pytest.mark.parametrize(
    ("method", "slot", "length"),
    [("PUT", "front", MB + OVERHEAD), ("PUT", "front", None), ("PUT", "front", "junk"),
     ("PUT", "nose", 9 * MB), ("PUT", "video", 2 * MB), ("POST", "front", 9 * MB)],
    ids=["at the limit", "no length", "junk length", "unknown slot", "video limit", "other method"],
)  # fmt: skip
def test_the_door_lets_everything_else_through(client, method, slot, length):
    limit(client, photo_max_mb=1, video_max_mb=2)
    headers = {} if length is None else {"content-length": length}

    async def go_on(request):
        return "on"

    request = Request(scope(method, UNKNOWN + slot, headers, app=client.app))
    assert asyncio.run(guard_upload(request, go_on)) == "on"


def test_the_qc_of_one_capture_does_not_hold_up_another_capture(client, pool, slow):
    a, b = new_capture(client), new_capture(client)
    assert all(put(client, b, slot).status_code == 200 for slot in REQUIRED)
    client.app.state.worker.pipeline.seconds = 0  # a job of the fake pipeline, without its pauses
    slow.held = a
    upload = pool.submit(put, client, a, "front")
    assert slow.inside.wait(2)  # A's QC runs and waits
    steps = [(client.post, "/api/v1/captures"), (client.post, f"/api/v1/captures/{b}/jobs"),
             (client.delete, f"/api/v1/captures/{b}")]  # a new capture, a job of B, B deleted  # fmt: skip
    answers = [pool.submit(*step).result(3).status_code for step in steps]  # 3 s each: a hang fails the test
    assert answers == [201, 202, 204] and not upload.done()
    slow.release.set()
    assert upload.result(3).status_code == 200


def test_two_uploads_to_one_capture_run_their_qc_one_after_the_other(client, pool, slow):
    a = slow.held = new_capture(client)
    first = pool.submit(put, client, a, "front")
    assert slow.inside.wait(2)
    second = pool.submit(put, client, a, "right45")
    time.sleep(0.1)  # nothing to wait for when something must not happen: this can pass too soon, never fail
    assert (len(slow.calls), second.done()) == (1, False)
    slow.release.set()
    assert (first.result(3).status_code, second.result(3).status_code) == (200, 200)
    warnings = client.get(f"/api/v1/captures/{a}").json()["qc"]["warnings"]
    assert [w["view"] for w in warnings] == ["left45"]  # the last QC saw both files


def test_a_delete_waits_for_the_qc_of_its_capture_and_the_upload_still_answers_200(client, pool, slow):
    a = slow.held = new_capture(client)
    upload = pool.submit(put, client, a, "front")
    assert slow.inside.wait(2)
    delete = pool.submit(client.delete, f"/api/v1/captures/{a}")
    time.sleep(0.1)
    assert not delete.done()
    slow.release.set()
    assert (upload.result(3).status_code, delete.result(3).status_code) == (200, 204)


def test_a_copy_over_the_limit_whose_folder_is_deleted_meanwhile_is_413_not_a_missing_file(tmp_path):
    folder, reads = tmp_path / "inputs", []
    folder.mkdir()

    def read(size):  # 1 MB, then one byte more: over the limit; the capture is deleted between the two
        reads.append(size)
        if len(reads) == 2:
            shutil.rmtree(folder)
        return JPEG + bytes(MB - 4) if len(reads) == 1 else b"x"

    with pytest.raises(ApiError) as error:
        receive(SimpleNamespace(read=read), "front", 1, folder)
    assert error.value.code == "file_too_large"


def test_a_delete_while_the_body_is_still_arriving_answers_404_and_leaves_nothing(client, pool):
    capture_id, halfway, release = new_capture(client), threading.Event(), threading.Event()
    form = httpx.Request("PUT", "http://x", files={"file": ("a.jpg", PHOTO, "image/jpeg")})
    whole = form.read()

    async def pause():  # the body stops in the middle until the delete is done
        halfway.set()
        await asyncio.to_thread(release.wait, 5)

    path, headers = (
        f"/api/v1/captures/{capture_id}/inputs/front",
        {"content-type": form.headers["content-type"]},
    )
    upload = pool.submit(asyncio.run, call(client.app, "PUT", path, headers, [whole[:40], whole[40:]], pause))
    assert halfway.wait(2)
    assert client.delete(f"/api/v1/captures/{capture_id}").status_code == 204
    release.set()
    status, body, _ = upload.result(3)
    data = client.app.state.settings.data_dir
    assert (status, body["error"]["code"]) == (404, "not_found")
    assert list(data.rglob("*.part")) == [] and not (data / "captures" / capture_id).exists()


def test_the_table_of_locks_is_empty_after_a_delete_and_after_an_unknown_id(client):
    capture_id = new_capture(client)
    assert [client.delete(f"/api/v1/captures/{i}").status_code for i in (capture_id, "A" * 22)] == [204, 404]
    gc.collect()
    assert len(client.app.state.store._locks) == 0
