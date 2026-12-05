import json
import secrets
import threading
import time
from typing import get_args

import pytest

from noseme_api.errors import ApiError
from noseme_api.pipeline.base import SLOTS
from noseme_api.store import Slot, Store, public


def qc_for(inputs):  # a valid report: ok when the three required photos are there
    ok = all(inputs[s] for s in ("front", "right45", "left45"))
    return {"version": "1.0", "ok": ok, "photos": [], "warnings": []}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "captures")


def put(store, capture_id, slot="front", data=b"\xff\xd8\xff", mime="image/jpeg", check=qc_for):
    part = store.inputs_dir(capture_id) / f"{secrets.token_hex(4)}.part"  # one name per call: threads use it
    part.write_bytes(data)
    return store.put_input(capture_id, slot, part, mime, check)


def test_the_slot_type_and_the_pipeline_slots_do_not_drift():
    assert get_args(Slot) == SLOTS


def test_create_writes_an_empty_record_with_updated_at_and_set_job_id_saves(store):
    record = store.create(limit=5)
    assert len(record["id"]) == 22 and list(record["inputs"]) == list(SLOTS)
    assert not any(record["inputs"].values())
    on_disk = json.loads((store.root / record["id"] / "capture.json").read_text())
    assert on_disk["updated_at"] and "updated_at" not in public(on_disk)  # for the auto-delete, never sent
    assert store.set_job_id(record["id"], "J" * 22)["job_id"] == store.get(record["id"])["job_id"] == "J" * 22


def test_a_file_is_stored_as_slot_dot_extension_and_a_replacement_leaves_only_the_new_one(store):
    capture_id = store.create(5)["id"]
    first = put(store, capture_id, "front", b"\xff\xd8\xff12", "image/jpeg")
    assert store.input_paths(first)["front"].read_bytes() == b"\xff\xd8\xff12"
    assert first["inputs"]["front"]["bytes"] == 5
    second = put(store, capture_id, "front", b"\x89PNG\r\n\x1a\n", "image/png")
    left = [p.name for p in (store.root / capture_id / "inputs").iterdir()]
    assert left == ["front.png"]  # no .jpg, no .part
    assert [s for s, path in store.input_paths(second).items() if path] == ["front"]


def test_a_capture_saved_before_extras_existed_reads_with_none(store):
    capture_id = store.create(5)["id"]
    path = store.root / capture_id / "capture.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "extras"}))
    assert store.get(capture_id)["extras"] == [] == store.input_paths(store.get(capture_id))["extras"]


def test_when_qc_crashes_the_record_still_matches_the_files(store):
    capture_id = store.create(5)["id"]

    def crash(inputs):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        put(store, capture_id, check=crash)
    record = store.get(capture_id)
    assert (record["inputs"]["front"]["type"], record["qc"], record["ready"]) == ("image/jpeg", None, False)


@pytest.mark.parametrize("captures", [1, 4], ids=["one capture", "four captures"])
def test_qc_runs_one_at_a_time(store, captures):
    ids, running, most = [store.create(5)["id"] for _ in range(captures)], [0], [0]

    def slow_check(inputs):
        running[0] += 1
        most[0] = max(most[0], running[0])
        time.sleep(0.02)
        running[0] -= 1
        return qc_for(inputs)

    slots = ("front", "right45", "left45", "right90")
    args = [
        (store, ids[n % captures], s, b"\xff\xd8\xff", "image/jpeg", slow_check) for n, s in enumerate(slots)
    ]
    uploads = [threading.Thread(target=put, args=a) for a in args]
    for upload in uploads:
        upload.start()
    for upload in uploads:
        upload.join()
    assert most[0] == 1 and sum(bool(i) for c in ids for i in store.get(c)["inputs"].values()) == 4


@pytest.mark.parametrize("method", ["_drop", "put_input", "remove_input"])
def test_every_method_with_a_slot_refuses_a_bad_one_before_it_touches_a_file(store, method):
    capture_id = store.create(5)["id"]
    put(store, capture_id)  # front.jpg is there
    part = store.inputs_dir(capture_id) / "x.part"
    part.write_bytes(b"1")
    args = {"_drop": (capture_id, "*"), "put_input": (capture_id, "../front", part, "image/jpeg", qc_for),
            "remove_input": (capture_id, "*", qc_for)}[method]  # fmt: skip
    with pytest.raises(ApiError) as error:
        getattr(store, method)(*args)
    assert (error.value.code, error.value.params) == ("invalid_request", {"field": "slot"})
    assert sorted(p.name for p in part.parent.iterdir()) == ["front.jpg", "x.part"]


@pytest.mark.parametrize("capture_id", ["A" * 22, "short", "../../etc/passwd", ".."])
def test_an_unknown_or_malformed_id_is_not_found_and_never_a_path(store, capture_id):
    with pytest.raises(ApiError) as error:
        store.get(capture_id)
    assert error.value.code == "not_found"
