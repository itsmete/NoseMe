"""Captures on disk: $NOSEME_DATA_DIR/captures/{id}/capture.json and inputs/{slot}.{ext}, one file per input
slot, plus inputs/{extra id}.{ext} for each extra photo. No database.

Slice D (jobs): `get_store` is a FastAPI dependency. `store.get(id)` reads a record,
`store.input_paths(record)` gives the `Inputs` for the pipeline, `store.set_job_id(id, job_id)` sets `job_id`.
`updated_at` lives in capture.json and every save refreshes it; `public(record)` hides it from the answers.
"""

import json
import os
import re
import secrets
import threading
import weakref
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Request

from noseme_api.errors import ApiError
from noseme_api.pipeline.base import REQUIRED, SLOTS, Inputs

# Same names as SLOTS; a test keeps them equal.
Slot = Literal["front", "right45", "left45", "right90", "left90", "video"]
Check = Callable[[Inputs], dict]  # pipeline.check_photos
EXT = {"image/jpeg": "jpg", "image/png": "png", "image/heic": "heic", "video/mp4": "mp4",
       "video/quicktime": "mov"}  # fmt: skip
ID = re.compile(r"[A-Za-z0-9_-]{22}")
_START = threading.Lock()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def public(record: dict) -> dict:
    """The record as the API answers it: without `updated_at`."""
    return {key: value for key, value in record.items() if key != "updated_at"}


def check_idle(record: dict, jobs) -> None:
    """409 `job_active` while the capture's job is queued or running. Hold `lock` over this and the change."""
    job_id = record["job_id"]
    try:
        active = job_id is not None and jobs.get(job_id).status in ("queued", "running")
    except ApiError:  # CASE: the job was deleted, so it is not active
        active = False
    if active:
        raise ApiError("job_active", {"job_id": job_id})


def _check_slot(slot: str) -> None:
    if slot not in SLOTS:  # CASE: a bad slot never reaches a glob or a file name
        raise ApiError("invalid_request", {"field": "slot"})


class Store:
    def __init__(self, root: Path):
        self.root = root
        self._short = threading.Lock()  # the leaf: only for `_locks` and the count in `create`
        self._locks = weakref.WeakValueDictionary()  # capture id -> RLock, see `lock`
        self._qc = threading.Lock()  # `check_photos` one at a time: the ML side has not said it is safe

    def lock(self, capture_id: str):
        """The reentrant lock of one capture. Hold it while it changes, its job starts or it is deleted.

        LOCK ORDER, the same on every path (upload, remove, job start, delete, retention sweep):
        capture lock, then the QC lock (`_qc`), then the worker (`_cond`), then the jobs (`jobs.lock`).
        Never take a capture lock while you hold a later one. Never hold two capture locks at once.
        `_short` is a leaf: nothing else is taken while it is held. The purge runs with the API stopped.
        DECISION: the table holds its locks weakly. An entry is dropped when no thread holds or waits for its
        lock, so the table never grows (not with deleted captures, not with ids nobody made). Safe: a dropped
        lock has no user, ids are random and never reused, and every path reads the record again (`get`) after
        it takes the lock, so a thread on a dead capture's old or new lock answers 404 and writes nothing.
        """
        self._dir(capture_id)  # CASE: a malformed id is 404 and never gets a lock
        with self._short:
            lock = self._locks.get(capture_id)
            if lock is None:
                lock = self._locks[capture_id] = threading.RLock()
            return lock

    def _dir(self, capture_id: str) -> Path:
        if not ID.fullmatch(capture_id):  # CASE: a malformed id is an unknown id, and never a path
            raise ApiError("not_found")
        return self.root / capture_id

    def _save(self, record: dict) -> None:
        record["updated_at"] = _now()
        path = self._dir(record["id"]) / "capture.json"
        path.with_suffix(".tmp").write_text(json.dumps(record), "utf-8")
        os.replace(path.with_suffix(".tmp"), path)  # atomic: a reader sees the old or the new record

    def _drop(self, capture_id: str, slot: str) -> None:
        _check_slot(slot)
        for old in (self._dir(capture_id) / "inputs").glob(f"{slot}.*"):  # the extension may differ
            old.unlink()

    def _recheck(self, record: dict, check: Check) -> dict:
        record["qc"], record["ready"] = None, False
        self._save(record)  # the record never claims more than the files hold, even if QC crashes
        with self._qc:
            record["qc"] = check(self.input_paths(record))
        record["ready"] = all(record["inputs"][slot] for slot in REQUIRED) and record["qc"]["ok"]
        self._save(record)
        return record

    def create(self, limit: int) -> dict:
        with self._short:  # DECISION: count and new folder together, so two requests never pass the limit
            if len(list(self.root.glob("*/capture.json"))) >= limit:
                raise ApiError("queue_full", headers={"Retry-After": "30"})
            now, capture_id = _now(), secrets.token_urlsafe(16)  # 16 random bytes = 22 characters
            (self.root / capture_id / "inputs").mkdir(parents=True)
            record = {"id": capture_id, "created_at": now, "inputs": dict.fromkeys(SLOTS), "extras": [],
                      "qc": None, "ready": False, "job_id": None}  # fmt: skip
            self._save(record)
            return record

    def get(self, capture_id: str) -> dict:
        try:
            record = json.loads((self._dir(capture_id) / "capture.json").read_text("utf-8"))
        except FileNotFoundError:
            raise ApiError("not_found") from None
        record.setdefault("extras", [])  # CASE: a capture saved before extras existed
        return record

    def inputs_dir(self, capture_id: str) -> Path:
        self.get(capture_id)  # 404 when there is no such capture
        return self._dir(capture_id) / "inputs"

    def input_paths(self, record: dict) -> Inputs:
        """The pipeline's inputs. The extras keep the order of `record["extras"]`, so QC's `extra_index` is
        the place there, for the capture answer and for the job's report.json alike."""
        folder = self._dir(record["id"]) / "inputs"
        paths: Inputs = {s: folder / f"{s}.{EXT[i['type']]}" if (i := record["inputs"][s]) else None
                         for s in SLOTS}  # fmt: skip
        return paths | {"extras": [folder / f"{x['id']}.{EXT[x['type']]}" for x in record["extras"]]}

    def put_input(self, capture_id: str, slot: str, part: Path, mime: str, check: Check) -> dict:
        """Move a received file (`part`, made in `inputs_dir`) into place, then run QC with `check`.
        The caller removes `part` when this raises before the move."""
        _check_slot(slot)
        with self.lock(capture_id):  # held from the file move to the save: no QC from older inputs
            record = self.get(capture_id)
            self._drop(capture_id, slot)
            size = part.stat().st_size
            os.replace(part, self._dir(capture_id) / "inputs" / f"{slot}.{EXT[mime]}")
            record["inputs"][slot] = {"type": mime, "bytes": size, "uploaded_at": _now()}
            return self._recheck(record, check)

    def remove_input(self, capture_id: str, slot: str, check: Check) -> dict:
        _check_slot(slot)
        with self.lock(capture_id):
            record = self.get(capture_id)
            if record["inputs"][slot] is None:  # CASE: already empty, answer 200 and change nothing
                return record
            self._drop(capture_id, slot)
            record["inputs"][slot] = None
            return self._recheck(record, check)

    def put_extra(self, capture_id: str, part: Path, mime: str, check: Check) -> tuple[dict, str]:
        """Add a received photo at the end of `extras` under a new id, then run QC. Gives (record, id).
        The caller removes `part` when this raises before the move."""
        with self.lock(capture_id):
            record = self.get(capture_id)
            extra_id = secrets.token_urlsafe(16)  # never used again: random, like a capture id
            size = part.stat().st_size
            os.replace(part, self._dir(capture_id) / "inputs" / f"{extra_id}.{EXT[mime]}")
            record["extras"].append({"id": extra_id, "type": mime, "bytes": size, "uploaded_at": _now()})
            return self._recheck(record, check), extra_id

    def remove_extra(self, capture_id: str, extra_id: str, check: Check) -> dict:
        """Delete one extra; the ones after it move up one place. An id not in the record is 404."""
        with self.lock(capture_id):
            record = self.get(capture_id)
            extra = next((x for x in record["extras"] if x["id"] == extra_id), None)
            if extra is None:  # CASE: unknown, malformed or already removed; never reaches a file name
                raise ApiError("not_found")
            (self._dir(capture_id) / "inputs" / f"{extra_id}.{EXT[extra['type']]}").unlink(missing_ok=True)
            record["extras"].remove(extra)
            return self._recheck(record, check)

    def set_job_id(self, capture_id: str, job_id: str | None) -> dict:
        with self.lock(capture_id):
            record = self.get(capture_id)
            record["job_id"] = job_id
            self._save(record)
            return record


def get_store(request: Request) -> Store:
    """`create_app` makes the store; DECISION: an app built without one still gets it on first use."""
    state = request.app.state
    with _START:
        if not hasattr(state, "store"):
            state.store = Store(state.settings.data_dir / "captures")
    return state.store
