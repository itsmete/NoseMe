"""The job worker (docs/API.md section 3.3): one thread, one job at a time, a FIFO queue, timeout and cancel.

Routes call `submit`, `queue_position`, `counts` and `cancel`, and read `ready`. Logs hold a job id, a status,
a stage and milliseconds, never a file name or a QC value.
"""

import logging
import shutil
import threading
from collections import deque

from noseme_api import jobs as model
from noseme_api.errors import ApiError
from noseme_api.jobs import Job, JobCancelled, JobStore, JobTimeout
from noseme_api.pipeline.base import Inputs, Pipeline
from noseme_api.settings import Settings

LOG = logging.getLogger("noseme_api.worker")
STOP_WAIT_S = 5  # the longest the app waits for the thread when it stops


def _log(job: Job) -> None:
    LOG.info("job %s %s %s %d ms", job.id, job.status, job.stage, model.public(job, 0, True)["elapsed_ms"])


class Worker:
    def __init__(self, settings: Settings, pipeline: Pipeline, jobs: JobStore):
        self.settings, self.pipeline, self.jobs = settings, pipeline, jobs
        self._ready = threading.Event()  # set when warmup() has returned
        self._queue: deque[tuple[str, Inputs]] = deque()
        self._running: str | None = None
        self._cancelled: set[str] = set()  # running jobs whose cancel was asked
        self._stopping = False
        self._cond = threading.Condition()  # one lock for the queue, the running job and the cancel marks
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def wait_ready(self, timeout: float) -> bool:
        return self._ready.wait(timeout)

    def wait_idle(self, timeout: float) -> bool:
        """True once the queue is empty and nothing runs. For tests; no polling needed."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._queue and self._running is None, timeout)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(STOP_WAIT_S)

    def submit(self, job_id: str, inputs: Inputs) -> None:
        """Put a created job at the end of the queue. Raises 429 `queue_full` when too many are waiting."""
        with self._cond:
            idle = self.ready and self._running is None and not self._queue  # CASE: it starts at once
            if not idle and len(self._queue) >= self.settings.queue_max:
                raise ApiError("queue_full", headers={"Retry-After": "30"})
            self._queue.append((job_id, inputs))
            self._cond.notify()

    def queue_position(self, job_id: str) -> int:
        """1 is next in line; 0 when the job is not waiting."""
        with self._cond:
            return next((i for i, (waiting, _) in enumerate(self._queue, 1) if waiting == job_id), 0)

    def is_cancelled(self, job_id: str) -> bool:
        """True from `cancel` of a running job until its pipeline has stopped and the job is deleted."""
        with self._cond:
            return job_id in self._cancelled

    def counts(self) -> dict:
        with self._cond:
            return {"running": int(self._running is not None), "waiting": len(self._queue)}

    def cancel(self, job_id: str) -> None:
        """Delete the job. A waiting one leaves the queue; a running one stops at its next progress call."""
        with self._cond:
            if self._running == job_id:
                self._cancelled.add(job_id)  # the thread deletes it when the pipeline has stopped
                return
            self._queue = deque(item for item in self._queue if item[0] != job_id)
        self.jobs.delete(job_id)  # any other state too; 404 `not_found` for an unknown id

    def _loop(self) -> None:
        try:
            self.pipeline.warmup()
            self._ready.set()
        except Exception:  # CASE: no models: `ready` stays false and each job fails as internal
            LOG.exception("warmup failed")
        else:  # DECISION: after `ready`, so the API answers at once; before the first job, never beside one
            try:
                self.pipeline.fill_demo(self.settings.demo_dir)
            except Exception:  # CASE: no demo head is not an error for jobs; the demo route answers 404
                LOG.exception("demo head failed")
        while True:
            try:
                with self._cond:
                    self._cond.wait_for(lambda: self._queue or self._stopping)
                    if self._stopping:
                        return
                    job_id, inputs = self._queue.popleft()
                    self._running = job_id
                    # In the lock, so no reader sees a job that left the queue and is still `queued`.
                    job = self.jobs.start(job_id, self.settings.job_timeout_s)
                _log(job)
                self._run(job, inputs)
            except Exception:  # CASE: a bug here (or a job missing from the store) must not stop the thread
                LOG.exception("worker error")
                with self._cond:
                    self._running = None
                    self._cond.notify_all()

    def _run(self, job: Job, inputs: Inputs) -> None:
        error = None
        try:
            if not self.ready:
                raise RuntimeError("models are not loaded")
            self.pipeline.reconstruct(inputs, job.out_dir, self._on_progress(job))
        except Exception as exc:  # CASE: any exception (a stage, model loading) fails this job only
            error = model.job_error(exc, self.settings)
            if error["code"] == "internal" and not isinstance(exc, JobCancelled):
                LOG.exception("job %s: unexpected error", job.id)
        self._end(job, error)

    def _on_progress(self, job: Job):
        def on_progress(stage: str, fraction: float) -> None:
            with self._cond:
                if job.id in self._cancelled or self._stopping:
                    raise JobCancelled
            if model.now() > job.deadline:
                raise JobTimeout
            self.jobs.progress(job.id, stage, fraction)

        return on_progress

    def _end(self, job: Job, error: dict | None) -> None:
        with self._cond:  # under the lock, so a cancel never falls between the check and the change
            cancelled = job.id in self._cancelled
            self._cancelled.discard(job.id)
            self._running = None
            if self._stopping:  # CASE: the app stops; job.json stays `running` and load() fails it next start
                pass
            elif cancelled:
                self.jobs.delete(job.id)
                LOG.info("job %s cancelled", job.id)
            elif error:
                shutil.rmtree(job.out_dir, ignore_errors=True)  # no partial files
                _log(self.jobs.fail(job.id, error))
            else:
                _log(self.jobs.finish(job.id))
            self._cond.notify_all()
