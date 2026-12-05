import queue
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from noseme_api import jobs as model
from noseme_api.errors import ApiError
from noseme_api.jobs import JobStore, public
from noseme_api.pipeline import get_pipeline
from noseme_api.pipeline.base import REQUIRED, SLOTS, PhotoRejectedError, ReconstructionFailedError
from noseme_api.settings import Settings
from noseme_api.worker import Worker

CAPTURE = "q3Zt9hVb2kLmN0pQrS1uVw"
T0 = datetime.fromisoformat("2026-12-06T12:31:20+03:00")
INTERNAL = "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin."
NO_FACE = {"code": "no_face", "severity": "error", "message": "Bu fotoğrafta yüz bulunamadı."}
QC = {"version": "1.0", "ok": False, "photos": [], "warnings": [NO_FACE]}


class Stub:
    """A pipeline the test controls: `reconstruct` reports qc and fit, tells `reached`, waits at `gate`."""

    name = "stub"

    def __init__(self):
        self.gate, self.warm = threading.Event(), threading.Event()
        self.gate.set(), self.warm.set()  # a test clears one to hold the job or the warmup
        self.reached, self.started, self.finished = queue.Queue(), [], []
        self.raises, self.hook, self.warmup_error = {}, None, None
        self.active = self.max_active = 0

    def warmup(self):
        assert self.warm.wait(2)
        if self.warmup_error:
            raise self.warmup_error

    def fill_demo(self, demo_dir): ...  # the Protocol has it; test_demo.py has a stub that records the call

    def reconstruct(self, inputs, out_dir, on_progress):
        tag = inputs["front"].name  # the test names each job by its front file
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            self.started.append(tag)
            (out_dir / "partial.bin").write_bytes(b"x")
            if tag in self.raises:  # before the first stage, as a model that cannot load
                raise self.raises[tag]
            on_progress("qc", 0.0)
            if self.hook:
                self.hook()
            on_progress("fit", 0.4)
            self.reached.put(tag)
            assert self.gate.wait(2)
            on_progress("export", 1.0)
            self.finished.append(tag)
        finally:
            self.active -= 1


@pytest.fixture
def rig(tmp_path):
    """`rig(stub=None, **settings)` gives a started worker over a stub pipeline, plus its store and stub."""
    made = []

    def build(stub=None, **settings):
        stub, store = stub or Stub(), JobStore(tmp_path / "jobs")
        worker = Worker(Settings(pipeline="fake", data_dir=tmp_path, **settings), stub, store)
        worker.start()
        made.append(worker)
        return worker, store, stub

    yield build
    for worker in made:
        worker.pipeline.gate.set(), worker.pipeline.warm.set()
        worker.stop()


def go(worker, store, tag):
    """Create a job and submit it. The stub knows it as `tag`."""
    job = store.create(CAPTURE)
    worker.submit(job.id, {slot: Path(tag) if slot == "front" else None for slot in SLOTS})
    return job.id


def test_jobs_run_one_at_a_time_in_order_with_positions_counts_and_progress(rig):
    worker, store, stub = rig()
    stub.gate.clear()
    a = go(worker, store, "a")
    assert stub.reached.get(timeout=2) == "a"
    b, c = go(worker, store, "b"), go(worker, store, "c")
    assert [worker.queue_position(i) for i in (a, b, c)] == [0, 1, 2]
    assert worker.counts() == {"running": 1, "waiting": 2}
    first = store.get(a)  # stage fit at 0.4: 0.05 + 0.05 + 0.35 * 0.4 = 0.24
    assert (first.status, first.stage, first.progress) == ("running", "fit", 0.24)
    assert store.get(b).status == "queued"
    stub.gate.set()
    assert worker.wait_idle(2)
    assert [store.get(i).status for i in (a, b, c)] == ["done"] * 3
    assert (stub.started, stub.max_active, stub.finished) == (["a", "b", "c"], 1, ["a", "b", "c"])


def test_more_waiting_jobs_than_queue_max_answer_429_queue_full_with_retry_after(rig):
    worker, store, stub = rig(queue_max=1)
    stub.gate.clear()
    go(worker, store, "a")
    stub.reached.get(timeout=2)
    go(worker, store, "b")  # the one place in the queue
    with pytest.raises(ApiError) as raised:
        go(worker, store, "c")
    error = raised.value
    assert (error.status, error.code, error.headers) == (429, "queue_full", {"Retry-After": "30"})
    assert worker.counts() == {"running": 1, "waiting": 1}


def test_a_job_past_its_deadline_fails_with_timeout_and_loses_its_partial_files(rig, monkeypatch):
    moment = [T0]
    monkeypatch.setattr(model, "now", lambda: moment[0])
    worker, store, stub = rig(job_timeout_s=90)  # deadline T0 + 90 s
    stub.hook = lambda: moment.__setitem__(0, T0 + timedelta(seconds=91))  # 1 s past it, at the next report
    a = go(worker, store, "a")
    assert worker.wait_idle(2)
    job = store.get(a)
    message = "Model 2 dakikada hazırlanamadı. Lütfen tekrar deneyin."  # 90 s = 1.5 minutes, rounded up
    assert (job.status, job.error) == ("failed", {"code": "timeout", "stage": None, "message": message})
    assert not job.out_dir.exists() and stub.finished == []


def test_cancel_of_a_waiting_job_takes_it_out_of_the_queue_and_deletes_it(rig):
    worker, store, stub = rig()
    stub.gate.clear()
    a = go(worker, store, "a")
    stub.reached.get(timeout=2)
    b = go(worker, store, "b")
    worker.cancel(b)
    assert (worker.queue_position(b), worker.counts()) == (0, {"running": 1, "waiting": 0})
    with pytest.raises(ApiError):
        store.get(b)
    stub.gate.set()
    assert worker.wait_idle(2)
    assert (stub.started, store.get(a).status) == (["a"], "done")


def test_cancel_of_a_running_job_stops_it_at_its_next_progress_report_and_deletes_it(rig, tmp_path):
    worker, store, stub = rig()
    stub.gate.clear()
    a = go(worker, store, "a")
    stub.reached.get(timeout=2)
    worker.cancel(a)
    assert worker.counts() == {"running": 1, "waiting": 0}  # it stops at its next report, not before
    stub.gate.set()
    assert worker.wait_idle(2)
    with pytest.raises(ApiError):
        store.get(a)
    assert not (tmp_path / "jobs" / a).exists() and stub.finished == []
    b = go(worker, store, "b")  # the worker goes on
    assert worker.wait_idle(2) and store.get(b).status == "done"


@pytest.mark.parametrize(("exc", "error"), [
    (PhotoRejectedError(QC), ("photo_rejected", "qc", "Bu fotoğrafta yüz bulunamadı.")),
    (ReconstructionFailedError("fit", "Hata."), ("reconstruction_failed", "fit", "Hata.")),
    (RuntimeError("model file missing"), ("internal", None, INTERNAL)),  # raised before the first stage
], ids=["photo_rejected", "reconstruction_failed", "unexpected"])  # fmt: skip
def test_each_error_fails_only_its_job_and_deletes_its_partial_files_and_the_worker_goes_on(rig, exc, error):
    worker, store, stub = rig()
    stub.raises["a"] = exc
    a, b = go(worker, store, "a"), go(worker, store, "b")
    assert worker.wait_idle(2)
    failed = store.get(a)
    assert (failed.status, tuple(failed.error.values())) == ("failed", error)
    assert not failed.out_dir.exists()  # while the next job, done, keeps its files
    assert (store.get(b).status, (store.get(b).out_dir / "partial.bin").exists()) == ("done", True)


def test_jobs_wait_for_warmup_and_ready_turns_true_when_it_returns(rig):
    stub = Stub()
    stub.warm.clear()
    worker, store, _ = rig(stub)
    a = go(worker, store, "a")
    assert (worker.ready, store.get(a).status) == (False, "queued")
    assert worker.counts() == {"running": 0, "waiting": 1}
    stub.warm.set()
    assert worker.wait_idle(2) and worker.ready and store.get(a).status == "done"


def test_a_failing_warmup_keeps_ready_false_and_fails_each_job_as_internal(rig):
    stub = Stub()
    stub.warmup_error = RuntimeError("no GPU")
    worker, store, _ = rig(stub)
    ids = [go(worker, store, tag) for tag in "ab"]
    assert worker.wait_idle(2)
    assert [(store.get(i).status, store.get(i).error["code"]) for i in ids] == [("failed", "internal")] * 2
    assert not worker.ready and stub.started == []  # reconstruct was never called


def test_is_cancelled_is_true_for_a_running_job_after_cancel_until_the_pipeline_stops(rig):
    worker, store, stub = rig()
    stub.gate.clear()
    a = go(worker, store, "a")
    stub.reached.get(timeout=2)
    assert not worker.is_cancelled(a)
    worker.cancel(a)
    assert worker.is_cancelled(a)
    stub.gate.set()
    assert worker.wait_idle(2) and not worker.is_cancelled(a)  # stopped and deleted: nothing is pending


def test_a_job_that_is_not_in_the_store_does_not_stop_the_thread(rig):
    worker, store, stub = rig()
    worker.submit("X" * 22, {slot: None for slot in SLOTS})
    a = go(worker, store, "a")
    assert worker.wait_idle(2) and (store.get(a).status, stub.started) == ("done", ["a"])


def test_stop_ends_the_thread_and_leaves_a_running_job_for_load_to_fail(rig, tmp_path):
    worker, store, stub = rig()
    stub.gate.clear()
    a = go(worker, store, "a")
    stub.reached.get(timeout=2)
    threading.Timer(0.05, stub.gate.set).start()  # the stub is let go while stop() waits for the thread
    worker.stop()
    assert not worker._thread.is_alive() and store.get(a).status == "running"
    fresh = JobStore(tmp_path / "jobs")
    fresh.load()
    assert (fresh.get(a).status, fresh.get(a).error["code"]) == ("failed", "internal")


def test_delete_removes_the_record_and_the_folder_and_an_unknown_id_is_not_found(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.create(CAPTURE)
    store.delete(job.id)
    assert not job.out_dir.parent.exists()
    for call in (store.get, store.delete):
        with pytest.raises(ApiError):
            call(job.id)


def test_end_to_end_with_the_fake_pipeline_a_job_ends_done_with_the_eight_files(tmp_path, check_schema):
    settings = Settings(pipeline="fake", fake_seconds=0, data_dir=tmp_path)
    store = JobStore(tmp_path / "jobs")
    worker = Worker(settings, get_pipeline(settings), store)
    worker.pipeline.demo_head = tmp_path / "no-demo-head.glb"  # tests never read the repo's outputs/
    worker.start()
    try:
        job = store.create(CAPTURE)
        worker.submit(job.id, {slot: Path(f"{slot}.jpg") if slot in REQUIRED else None for slot in SLOTS})
        assert worker.wait_idle(10) and worker.ready
    finally:
        worker.stop()
    done = store.get(job.id)
    assert {p.name for p in done.out_dir.iterdir()} == set(model.FILES)
    answer = public(done, 0, worker.ready)
    check_schema("api_job", answer)
    assert (answer["status"], answer["progress"], answer["message"]) == ("done", 1.0, "Model hazır.")
