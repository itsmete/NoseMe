import json
import re
from datetime import datetime, timedelta

import pytest

from noseme_api import jobs
from noseme_api.errors import ApiError
from noseme_api.jobs import WEIGHTS, JobCancelled, JobStore, JobTimeout, job_error, public
from noseme_api.pipeline.base import STAGES, PhotoRejectedError, ReconstructionFailedError
from noseme_api.settings import Settings

CAPTURE = "q3Zt9hVb2kLmN0pQrS1uVw"
T0 = datetime.fromisoformat("2026-12-06T12:31:20+03:00")  # the time of the example in docs/API.md
INTERNAL = "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin."
LINES = {  # the table of section 3.3
    "qc": "Fotoğraflar kontrol ediliyor", "landmarks": "Yüz noktaları bulunuyor",
    "fit": "Kafa modeli oturtuluyor", "nose": "Burun kişiye uyarlanıyor",
    "texture": "Ten dokusu giydiriliyor", "tools": "Burun araçları hazırlanıyor",
    "export": "Model kaydediliyor",
}  # fmt: skip


@pytest.fixture
def clock(monkeypatch):
    """`clock[0]` is the time of `jobs.now()`."""
    moment = [T0]
    monkeypatch.setattr(jobs, "now", lambda: moment[0])
    return moment


@pytest.fixture
def store(tmp_path, clock):
    return JobStore(tmp_path / "jobs")


def running(store):
    return store.start(store.create(CAPTURE).id, 600)


def test_the_weights_are_the_seven_stages_in_order_and_add_up_to_one():
    assert tuple(WEIGHTS) == STAGES and sum(WEIGHTS.values()) == pytest.approx(1)


@pytest.mark.parametrize(("stage", "fraction", "progress"), [
    ("qc", 0.0, 0.0),
    ("fit", 0.4, 0.24),  # 0.05 + 0.05 + 0.35 * 0.4
    ("texture", 0.5, 0.75),  # 0.05 + 0.05 + 0.35 + 0.20 + 0.20 * 0.5
    ("export", 1.0, 1.0),  # 0.95 + 0.05
    ("fit", 1.7, 0.45),  # a fraction above 1 counts as 1: 0.05 + 0.05 + 0.35
])  # fmt: skip
def test_progress_is_the_weights_before_plus_the_share_of_this_stage(store, stage, fraction, progress):
    job = store.progress(store.create(CAPTURE).id, stage, fraction)
    assert (job.stage, job.progress, job.stage_progress) == (stage, progress, min(fraction, 1.0))


def test_progress_never_goes_down_even_when_a_stage_or_fraction_goes_back(store):
    job_id = store.create(CAPTURE).id
    calls = [("fit", 0.4), ("fit", 0.2), ("qc", 0.9), ("nose", 0.0)]
    assert [store.progress(job_id, s, f).progress for s, f in calls] == [0.24, 0.24, 0.24, 0.45]  # last: 0.45


@pytest.mark.parametrize(("stage", "line"), LINES.items())
def test_a_running_job_shows_the_line_of_its_stage(store, stage, line):
    job = store.progress(running(store).id, stage, 0.5)
    assert public(job, 0, True)["message"] == line


def test_a_started_job_is_in_stage_qc_with_a_start_time_and_a_deadline(store):
    job = running(store)
    assert (job.status, job.stage, job.stage_progress, job.progress) == ("running", "qc", 0.0, 0.0)
    assert (job.started_at, job.deadline) == ("2026-12-06T12:31:20.000+03:00", T0 + timedelta(seconds=600))
    assert public(job, 0, True)["message"] == LINES["qc"]


@pytest.fixture
def answers(store):
    """The four statuses as API answers: a queued job in place 2, then running, done and failed ones."""
    error = job_error(ReconstructionFailedError("fit", "Yüz oturtulamadı."), Settings())
    made = [store.create(CAPTURE), running(store), store.finish(running(store).id)]
    made.append(store.fail(running(store).id, error))
    return {job.status: public(job, 2, True) for job in made}


def test_every_status_gives_an_answer_that_fits_the_schema(answers, check_schema):
    assert list(answers) == ["queued", "running", "done", "failed"]
    for answer in answers.values():
        check_schema("api_job", answer)


def test_messages_and_queue_position_per_status(answers, store):
    assert [(a["queue_position"], a["message"]) for a in answers.values()] == [
        (2, "Sırada bekliyor. Sıranız: 2."), (0, LINES["qc"]), (0, "Model hazır."), (0, "Yüz oturtulamadı."),
    ]  # fmt: skip
    assert public(store.create(CAPTURE), 2, False)["message"] == "Sistem hazırlanıyor."  # not ready


def test_files_are_the_eight_urls_when_done_and_null_otherwise(answers):
    names = ["head.glb", "head.obj", "head.mtl", "texture.png", "tools.json", "landmarks.json", "views.json",
             "report.json"]  # fmt: skip
    assert answers["done"]["files"] == {n: f"/api/v1/jobs/{answers['done']['id']}/files/{n}" for n in names}
    assert [answers[s]["files"] for s in ("queued", "running", "failed")] == [None, None, None]


def test_a_done_job_is_at_progress_1_in_the_last_stage(store):
    job = store.finish(running(store).id)
    assert (job.progress, job.stage, job.stage_progress) == (1.0, "export", 1.0)


def test_elapsed_ms_runs_from_created_at_to_now_and_stops_at_finished_at(store, clock):
    job = running(store)
    clock[0] = T0 + timedelta(seconds=3, milliseconds=150)
    assert public(job, 0, True)["elapsed_ms"] == 3150
    clock[0] = T0 + timedelta(seconds=6, milliseconds=400)
    done = store.finish(job.id)
    clock[0] = T0 + timedelta(hours=1)
    assert (done.finished_at, public(done, 0, True)["elapsed_ms"]) == ("2026-12-06T12:31:26.400+03:00", 6400)


QC = {"version": "1.0", "ok": False, "photos": [], "warnings": [
    {"code": "multiple_faces", "severity": "warning", "message": "Birden fazla yüz."},
    {"code": "no_face", "severity": "error", "view": "front", "message": "Bu fotoğrafta yüz bulunamadı."},
    {"code": "blurry", "severity": "error", "view": "left45", "message": "Bulanık."},
]}  # fmt: skip


@pytest.mark.parametrize(("exc", "error"), [
    (PhotoRejectedError(QC), ("photo_rejected", "qc", "Bu fotoğrafta yüz bulunamadı.")),  # not the warning
    (ReconstructionFailedError("fit", "Hata."), ("reconstruction_failed", "fit", "Hata.")),
    (JobTimeout(), ("timeout", None, "Model 10 dakikada hazırlanamadı. Lütfen tekrar deneyin.")),
    (JobCancelled(), ("internal", None, INTERNAL)),
    (RuntimeError("boom"), ("internal", None, INTERNAL)),
])  # fmt: skip
def test_an_exception_becomes_the_error_of_section_4_2(exc, error):
    assert job_error(exc, Settings()) == dict(zip(("code", "stage", "message"), error, strict=True))


@pytest.mark.parametrize(("seconds", "minutes"), [(600, 10), (601, 11), (60, 1), (90, 2)])  # rounded up
def test_the_timeout_text_names_the_job_timeout_in_minutes(seconds, minutes):
    message = job_error(JobTimeout(), Settings(job_timeout_s=seconds))["message"]
    assert message == f"Model {minutes} dakikada hazırlanamadı. Lütfen tekrar deneyin."


def test_a_job_has_a_22_character_id_an_out_folder_and_job_json_saved_on_each_status_change(store, tmp_path):
    job = store.create(CAPTURE)
    path = tmp_path / "jobs" / job.id / "job.json"
    assert re.fullmatch(r"[A-Za-z0-9_-]{22}", job.id) and job.out_dir == path.parent / "out"
    assert job.out_dir.is_dir() and json.loads(path.read_text("utf-8"))["status"] == "queued"
    store.start(job.id, 600)
    assert json.loads(path.read_text("utf-8"))["status"] == "running"
    store.progress(job.id, "fit", 0.4)  # a tick is not saved
    assert (json.loads(path.read_text("utf-8"))["progress"], store.get(job.id).progress) == (0.0, 0.24)
    store.finish(job.id)
    assert json.loads(path.read_text("utf-8"))["status"] == "done" and not path.with_suffix(".tmp").exists()


def test_load_keeps_done_and_failed_jobs_and_fails_the_others_as_internal(store, tmp_path, clock):
    error = {"code": "timeout", "stage": None, "message": "Süre doldu."}
    ids = [store.create(CAPTURE).id, running(store).id, store.finish(running(store).id).id,
           store.fail(running(store).id, error).id]  # fmt: skip
    clock[0] = T0 + timedelta(minutes=5)
    fresh = JobStore(tmp_path / "jobs")
    fresh.load()
    queued, was_running, done, failed = (fresh.get(i) for i in ids)
    assert [j.status for j in (queued, was_running, done, failed)] == ["failed", "failed", "done", "failed"]
    assert queued.error == was_running.error == {"code": "internal", "stage": None, "message": INTERNAL}
    assert queued.finished_at == "2026-12-06T12:36:20.000+03:00"  # T0 + 5 minutes
    assert (failed.error, done.progress, done.out_dir) == (error, 1.0, tmp_path / "jobs" / done.id / "out")


def test_get_returns_a_copy_and_an_unknown_or_malformed_id_is_not_found(store):
    job = store.create(CAPTURE)
    job.progress = 0.9
    assert store.get(job.id).progress == 0.0
    for bad in ("A" * 22, "../../etc", ""):
        with pytest.raises(ApiError) as raised:
            store.get(bad)
        assert (raised.value.status, raised.value.code) == (404, "not_found")


def test_a_job_json_saved_with_whole_seconds_still_loads(store, tmp_path):
    job = store.finish(running(store).id)
    path = tmp_path / "jobs" / job.id / "job.json"
    old = json.loads(path.read_text("utf-8")) | {"created_at": "2026-12-06T12:31:20+03:00",
                                                 "finished_at": "2026-12-06T12:31:26+03:00"}  # fmt: skip
    path.write_text(json.dumps(old), "utf-8")
    fresh = JobStore(tmp_path / "jobs")
    fresh.load()
    assert public(fresh.get(job.id), 0, True)["elapsed_ms"] == 6000
