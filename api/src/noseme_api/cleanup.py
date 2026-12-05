"""Delete my data (docs/API.md section 3.6): `delete_capture`, and the thread that deletes old captures."""

import logging
import shutil
import threading
from contextlib import suppress
from datetime import datetime, timedelta

from noseme_api.errors import ApiError
from noseme_api.jobs import JobStore, now
from noseme_api.settings import Settings
from noseme_api.store import Store
from noseme_api.worker import STOP_WAIT_S, Worker

LOG = logging.getLogger("noseme_api.cleanup")
SWEEP_EVERY_S = 600  # 10 minutes


def delete_capture(store: Store, jobs: JobStore, worker: Worker, capture_id: str) -> None:
    """Delete a capture, its inputs and every job it had, with their files. 404 `not_found` if unknown."""
    with store.lock(capture_id):  # lock order: `Store.lock`; no upload or job start fits in between
        store.get(capture_id)
        for job_id in jobs.of_capture(capture_id):  # not `record["job_id"]`: there may be more than one
            worker.cancel(job_id)  # a running one stops at its next report, then the worker deletes it
        shutil.rmtree(store.root / capture_id, ignore_errors=True)  # as JobStore.delete


class Retention:
    """Deletes captures nobody changed for `retention_h` hours, and jobs whose capture folder is gone."""

    def __init__(self, settings: Settings, store: Store, jobs: JobStore, worker: Worker):
        self.settings, self.store, self.jobs, self.worker = settings, store, jobs, worker
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="retention", daemon=True)

    def start(self) -> None:
        self._sweep_safely()  # DECISION: the first sweep ends before the app answers, so old data never shows
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()  # the thread waits on this event, so it wakes at once
        self._thread.join(STOP_WAIT_S)

    def _loop(self) -> None:
        while not self._stop.wait(SWEEP_EVERY_S):
            self._sweep_safely()

    def _sweep_safely(self) -> None:
        try:
            self.sweep()
        except Exception:  # CASE: a bug here must not stop the app or the thread
            LOG.exception("retention sweep failed")

    def _older(self, capture_id: str, limit: datetime) -> bool:
        try:
            return datetime.fromisoformat(self.store.get(capture_id)["updated_at"]) < limit
        except (ApiError, OSError, ValueError, KeyError, TypeError):  # CASE: gone or unreadable: skip it
            return False

    def sweep(self, moment: datetime | None = None) -> None:
        limit = (moment or now()) - timedelta(hours=self.settings.retention_h)
        old = orphans = 0
        for path in sorted(self.store.root.glob("*/capture.json")):  # a list: the loop deletes folders
            capture_id = path.parent.name
            if not self._older(capture_id, limit):  # no lock for a capture that is not old, or a bad name
                continue
            with self.store.lock(capture_id):  # DECISION: one capture's lock at a time, never two
                if self._older(capture_id, limit):  # again, so an upload cannot slip in between
                    delete_capture(self.store, self.jobs, self.worker, capture_id)
                    old += 1
        for job_id, capture_id in self.jobs.owners().items():  # after the captures, so theirs are gone
            if not (self.store.root / capture_id).is_dir():  # CASE: left over after a crash
                with suppress(ApiError):  # CASE: the worker deleted it meanwhile
                    self.worker.cancel(job_id)
                orphans += 1
        if old or orphans:
            LOG.info("retention: deleted %d old captures and %d jobs without a capture", old, orphans)
