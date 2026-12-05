"""Captures on disk: $NOSEME_DATA_DIR/captures/{id}/capture.json and inputs/{slot}.{ext}. No database.

Slice D (jobs): `get_store` is a FastAPI dependency. `store.get(id)` reads a record,
`store.input_paths(record)` gives the `Inputs` for the pipeline, `store.set_job_id(id, job_id)` sets `job_id`.
`updated_at` lives in capture.json and every save refreshes it; `public(record)` hides it from the answers.
"""

import json
import os
import re
import secrets
import threading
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
        self.lock = threading.RLock()  # one write and one QC run at a time; reentrant, the routes hold it too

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
        record["qc"] = check(self.input_paths(record))
        record["ready"] = all(record["inputs"][slot] for slot in REQUIRED) and record["qc"]["ok"]
        self._save(record)
        return record

    def create(self, limit: int) -> dict:
        with self.lock:
            if len(list(self.root.glob("*/capture.json"))) >= limit:
                raise ApiError("queue_full", headers={"Retry-After": "30"})
            now, capture_id = _now(), secrets.token_urlsafe(16)  # 16 random bytes = 22 characters
            (self.root / capture_id / "inputs").mkdir(parents=True)
            record = {"id": capture_id, "created_at": now, "inputs": dict.fromkeys(SLOTS), "qc": None,
                      "ready": False, "job_id": None}  # fmt: skip
            self._save(record)
            return record

    def get(self, capture_id: str) -> dict:
        try:
            return json.loads((self._dir(capture_id) / "capture.json").read_text("utf-8"))
        except FileNotFoundError:
            raise ApiError("not_found") from None

    def inputs_dir(self, capture_id: str) -> Path:
        self.get(capture_id)  # 404 when there is no such capture
        return self._dir(capture_id) / "inputs"

    def input_paths(self, record: dict) -> Inputs:
        folder = self._dir(record["id"]) / "inputs"
        return {s: folder / f"{s}.{EXT[i['type']]}" if (i := record["inputs"][s]) else None for s in SLOTS}

    def put_input(self, capture_id: str, slot: str, part: Path, mime: str, check: Check) -> dict:
        """Move a received file (`part`, made in `inputs_dir`) into place, then run QC with `check`.
        The caller removes `part` when this raises before the move."""
        _check_slot(slot)
        with self.lock:
            record = self.get(capture_id)
            self._drop(capture_id, slot)
            size = part.stat().st_size
            os.replace(part, self._dir(capture_id) / "inputs" / f"{slot}.{EXT[mime]}")
            record["inputs"][slot] = {"type": mime, "bytes": size, "uploaded_at": _now()}
            return self._recheck(record, check)

    def remove_input(self, capture_id: str, slot: str, check: Check) -> dict:
        _check_slot(slot)
        with self.lock:
            record = self.get(capture_id)
            if record["inputs"][slot] is None:  # CASE: already empty, answer 200 and change nothing
                return record
            self._drop(capture_id, slot)
            record["inputs"][slot] = None
            return self._recheck(record, check)

    def set_job_id(self, capture_id: str, job_id: str | None) -> dict:
        with self.lock:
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
