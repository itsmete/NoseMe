"""The job of docs/API.md section 3.3 as plain code: record, storage, progress, message and error. No threads.

Saved as $NOSEME_DATA_DIR/jobs/{id}/job.json; the pipeline writes into $NOSEME_DATA_DIR/jobs/{id}/out/.
The worker (J2) raises `JobTimeout` or `JobCancelled` from `on_progress`; the routes (J3) send `public()`.
"""

import json
import math
import os
import secrets
import shutil
import threading
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from noseme_api.errors import ERRORS, ApiError
from noseme_api.pipeline.base import PhotoRejectedError, ReconstructionFailedError
from noseme_api.settings import Settings

Status = Literal["queued", "running", "done", "failed"]
# Section 3.3: the weight of each stage in `progress` (they add up to 1) and its `message`.
WEIGHTS = {"qc": 0.05, "landmarks": 0.05, "fit": 0.35, "nose": 0.20, "texture": 0.20, "tools": 0.10,
           "export": 0.05}  # fmt: skip
MESSAGES = {
    "qc": "Fotoğraflar kontrol ediliyor",
    "landmarks": "Yüz noktaları bulunuyor",
    "fit": "Kafa modeli oturtuluyor",
    "nose": "Burun kişiye uyarlanıyor",
    "texture": "Ten dokusu giydiriliyor",
    "tools": "Burun araçları hazırlanıyor",
    "export": "Model kaydediliyor",
}
FILES = ("head.glb", "head.obj", "head.mtl", "texture.png", "tools.json", "landmarks.json", "views.json",
         "report.json")  # fmt: skip  # section 3.4
INTERNAL = ERRORS["internal"][1]
NOT_SENT = ("out_dir", "deadline")  # internal fields: neither saved nor answered


class JobTimeout(Exception):
    """The worker raises it from `on_progress` when the job is past its deadline."""


class JobCancelled(Exception):
    """The worker raises it from `on_progress` when the job is deleted while it runs."""


def now() -> datetime:
    return datetime.now().astimezone()


def _stamp(moment: datetime) -> str:  # DECISION: milliseconds, so `elapsed_ms` is exact; old files still load
    return moment.isoformat(timespec="milliseconds")


@dataclass
class Job:
    """The fields of api_job.schema.json, plus `out_dir` and `deadline` (when `now()` passes it: timeout)."""

    id: str
    capture_id: str
    out_dir: Path
    created_at: str
    status: Status = "queued"
    stage: str | None = None
    stage_progress: float | None = None
    progress: float = 0.0
    started_at: str | None = None
    finished_at: str | None = None
    error: dict | None = None
    deadline: datetime | None = None


def update_progress(job: Job, stage: str, fraction: float) -> None:
    """For `on_progress(stage, fraction)`: the weights before this stage plus its share. Never goes down."""
    fraction = min(max(fraction, 0.0), 1.0)
    names = list(WEIGHTS)
    before = sum(WEIGHTS[name] for name in names[: names.index(stage)])
    job.stage, job.stage_progress = stage, fraction
    job.progress = max(job.progress, min(1.0, round(before + WEIGHTS[stage] * fraction, 4)))


def _error(code: str, stage: str | None, message: str) -> dict:
    return {"code": code, "stage": stage, "message": message}


def job_error(exc: BaseException, settings: Settings) -> dict:
    """The `error` of a failed job (section 4.2) for the exception that ended the run."""
    if isinstance(exc, PhotoRejectedError):  # DECISION: the stage is qc, where photos are rejected
        first = next((w["message"] for w in exc.qc["warnings"] if w["severity"] == "error"), INTERNAL)
        return _error("photo_rejected", "qc", first)
    if isinstance(exc, ReconstructionFailedError):
        return _error("reconstruction_failed", exc.stage, exc.message)
    if isinstance(exc, JobTimeout):
        minutes = math.ceil(settings.job_timeout_s / 60)
        return _error("timeout", None, f"Model {minutes} dakikada hazırlanamadı. Lütfen tekrar deneyin.")
    return _error("internal", None, INTERNAL)


def _message(job: Job, queue_position: int, ready: bool) -> str:
    if job.status == "queued":
        return f"Sırada bekliyor. Sıranız: {queue_position}." if ready else "Sistem hazırlanıyor."
    if job.status == "done":
        return "Model hazır."
    return job.error["message"] if job.status == "failed" else MESSAGES[job.stage or "qc"]


def _fields(job: Job) -> dict:
    return {key: value for key, value in asdict(job).items() if key not in NOT_SENT}


def public(job: Job, queue_position: int, ready: bool) -> dict:
    """The API answer (api_job.schema.json). `queue_position` counts only while the job is queued."""
    end = datetime.fromisoformat(job.finished_at) if job.finished_at else now()
    elapsed_ms = (end - datetime.fromisoformat(job.created_at)) // timedelta(milliseconds=1)  # exact
    done = job.status == "done"
    return _fields(job) | {
        "queue_position": queue_position if job.status == "queued" else 0,
        "message": _message(job, queue_position, ready),
        "elapsed_ms": max(0, elapsed_ms),
        "files": {name: f"/api/v1/jobs/{job.id}/files/{name}" for name in FILES} if done else None,
    }


class JobStore:
    """Jobs in memory and in job.json. Every method takes `lock`; hold it (it is reentrant) to do several.

    Methods return copies, so a reader never sees a job half way through an update.
    """

    def __init__(self, root: Path):
        self.root, self.lock, self._jobs = root, threading.RLock(), {}

    def _job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:  # CASE: an unknown or malformed id is not_found, and never becomes a path
            raise ApiError("not_found") from None

    def _change(self, job_id: str, **fields) -> Job:
        """Set fields, save job.json (a status change; atomic: old file or new file), return a copy."""
        with self.lock:
            job = self._job(job_id)
            for key, value in fields.items():
                setattr(job, key, value)
            path = job.out_dir.parent / "job.json"
            path.with_suffix(".tmp").write_text(json.dumps(_fields(job)), "utf-8")
            os.replace(path.with_suffix(".tmp"), path)
            return replace(job)

    def load(self) -> None:
        """At start. `done` and `failed` come back as they were; the others were cut off by the stop."""
        with self.lock:
            for path in sorted(self.root.glob("*/job.json")):
                try:
                    job = Job(**json.loads(path.read_text("utf-8")), out_dir=path.parent / "out")
                except (ValueError, TypeError):  # CASE: an unreadable file is skipped, the start goes on
                    continue
                self._jobs[job.id] = job
                if job.status in ("queued", "running"):
                    error = _error("internal", None, INTERNAL)
                    self._change(job.id, status="failed", finished_at=_stamp(now()), error=error)

    def create(self, capture_id: str) -> Job:
        with self.lock:
            job_id = secrets.token_urlsafe(16)  # 16 random bytes = 22 characters
            out_dir = self.root / job_id / "out"
            out_dir.mkdir(parents=True)
            self._jobs[job_id] = Job(job_id, capture_id, out_dir, _stamp(now()))
            return self._change(job_id)

    def get(self, job_id: str) -> Job:
        with self.lock:
            return replace(self._job(job_id))

    def start(self, job_id: str, timeout_s: float) -> Job:
        """queued to running, in stage `qc` (DECISION: so a running job always has a stage)."""
        moment = now()
        deadline = moment + timedelta(seconds=timeout_s)
        return self._change(job_id, status="running", stage="qc", stage_progress=0.0,
                            started_at=_stamp(moment), deadline=deadline)  # fmt: skip

    def progress(self, job_id: str, stage: str, fraction: float) -> Job:
        """Not saved: job.json changes with the status only."""
        with self.lock:
            update_progress(self._job(job_id), stage, fraction)
            return self.get(job_id)

    def finish(self, job_id: str) -> Job:
        return self._change(job_id, status="done", stage="export", stage_progress=1.0, progress=1.0,
                            finished_at=_stamp(now()))  # fmt: skip

    def fail(self, job_id: str, error: dict) -> Job:
        return self._change(job_id, status="failed", error=error, finished_at=_stamp(now()))

    def owners(self) -> dict[str, str]:
        """Job id to capture id, for every job."""
        with self.lock:
            return {job.id: job.capture_id for job in self._jobs.values()}

    def of_capture(self, capture_id: str) -> list[str]:
        """The ids of every job of a capture: it can have had more than one."""
        return [job_id for job_id, owner in self.owners().items() if owner == capture_id]

    def delete(self, job_id: str) -> None:
        """Forget the job and remove its folder, output included."""
        with self.lock:
            job = self._job(job_id)
            del self._jobs[job_id]
            shutil.rmtree(job.out_dir.parent, ignore_errors=True)
