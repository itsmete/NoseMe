"""The demo head (docs/API.md section 3.7, decision 20): the setting, the route, the folder fill.
Every file here is invented bytes; no test reads assets/ or the real outputs/."""

import logging
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient
from test_job_routes import error
from test_worker import Stub, go

from noseme_api.app import create_app
from noseme_api.jobs import JobStore
from noseme_api.pipeline.fake import FakePipeline
from noseme_api.pipeline.real import RealPipeline
from noseme_api.settings import Settings
from noseme_api.worker import Worker

FILES = {"head.glb": ("model/gltf-binary", b"glTF invented"), "hero.png": ("image/png", b"\x89PNG invented")}
OTHER_NAMES = ["job.json", "HEAD.GLB", "..%2Fhead.glb", "%2e%2e%2fhead.glb", "head.glb%00"]


@pytest.mark.parametrize(
    ("env", "folder"),
    [
        ({}, "data/demo"),
        ({"NOSEME_DATA_DIR": "/srv/x"}, "/srv/x/demo"),
        ({"NOSEME_DATA_DIR": "/srv/x", "NOSEME_DEMO_DIR": "/srv/y"}, "/srv/y"),
        ({"NOSEME_DATA_DIR": "/srv/x", "NOSEME_DEMO_DIR": ""}, "/srv/x/demo"),
    ],
    ids=["default", "follows the data dir", "override", "empty is not set"],
)
def test_the_demo_folder_is_the_data_dir_demo_unless_the_environment_sets_it(env, folder):
    assert Settings.from_env(env).demo_dir == Path(folder)


@pytest.fixture
def served(tmp_path):
    """(client, demo folder, its parent). The app has no lifespan, so its worker never fills the folder."""
    settings = Settings(pipeline="fake", data_dir=tmp_path)
    settings.demo_dir.mkdir()
    return TestClient(create_app(settings), raise_server_exceptions=False), settings.demo_dir, tmp_path


@pytest.mark.parametrize("name", FILES)
def test_each_demo_file_answers_200_with_its_type_its_bytes_and_a_one_hour_cache(served, name):
    client, folder, _ = served
    media_type, data = FILES[name]
    (folder / name).write_bytes(data)
    response = client.get(f"/api/v1/demo/{name}")
    assert response.status_code == 200
    assert (response.headers["content-type"], response.content) == (media_type, data)
    assert response.headers["cache-control"] == "max-age=3600"


@pytest.mark.parametrize("name", [*FILES, *OTHER_NAMES])
def test_a_missing_file_or_any_other_name_answers_404_not_found_in_error_shape(served, check_schema, name):
    client, folder, parent = served  # head.glb and hero.png are missing; the other names exist as files
    for path in (folder / "job.json", folder / "HEAD.GLB", parent / "head.glb"):  # the last is one level up
        path.write_bytes(b"secret")
    response = client.get(f"/api/v1/demo/{name}")
    assert error(response) == (404, "not_found")
    check_schema("api_error", response.json())


@pytest.fixture
def ml(monkeypatch):
    """A `noseme_ml` whose `write_demo_head` writes invented bytes, plus one file the route does not serve."""
    module = ModuleType("noseme_ml")
    module.calls, module.fail = [], None

    def write_demo_head(out_dir):
        module.calls.append(out_dir)
        (out_dir / "head.glb").write_bytes(b"new glb")
        if module.fail:
            raise module.fail
        (out_dir / "hero.png").write_bytes(b"new png")
        (out_dir / "notes.txt").write_bytes(b"not for the demo folder")

    module.write_demo_head = write_demo_head
    monkeypatch.setitem(sys.modules, "noseme_ml", module)
    return module


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_real_fill_writes_both_files_into_a_new_folder_and_leaves_no_temp_folder_or_extra_file(ml, tmp_path):
    folder = tmp_path / "demo"
    RealPipeline().fill_demo(folder)
    assert names(folder) == ["head.glb", "hero.png"]
    assert [(folder / n).read_bytes() for n in names(folder)] == [b"new glb", b"new png"]
    assert [call.parent for call in ml.calls] == [folder]  # the writer got a folder inside the demo folder


def test_real_fill_without_a_writer_writes_nothing_and_raises_nothing(ml, tmp_path, caplog):
    del ml.write_demo_head  # CASE: part 1 of #158 has not landed
    with caplog.at_level(logging.INFO):
        RealPipeline().fill_demo(tmp_path / "demo")
    assert not (tmp_path / "demo").exists()
    assert "write_demo_head" in caplog.text


def test_real_fill_whose_writer_raises_leaves_no_file_and_no_temp_folder(ml, tmp_path):
    ml.fail = RuntimeError("no assets")  # the writer has already written head.glb when it raises
    with pytest.raises(RuntimeError, match="no assets"):
        RealPipeline().fill_demo(tmp_path / "demo")
    assert names(tmp_path / "demo") == []


@pytest.mark.parametrize(
    ("present", "calls"), [(["head.glb", "hero.png"], 0), (["head.glb"], 1), (["hero.png"], 1)],
    ids=["both files: writer not called", "no hero.png: called", "no head.glb: called"],
)  # fmt: skip
def test_real_fill_calls_the_writer_only_when_a_file_is_missing(ml, tmp_path, present, calls):
    for name in present:
        (tmp_path / name).write_bytes(b"old")
    RealPipeline().fill_demo(tmp_path)
    assert len(ml.calls) == calls
    assert (tmp_path / "head.glb").read_bytes() == (b"new glb" if calls else b"old")


@pytest.fixture
def mock_head(tmp_path):
    """A stand-in for outputs/demo/head.glb, with a hero.png next to it that must never be copied."""
    source = tmp_path / "source" / "head.glb"
    source.parent.mkdir()
    source.write_bytes(b"mock glb")
    (source.parent / "hero.png").write_bytes(b"mock png")
    return source


def test_fake_fill_copies_the_mock_head_as_head_glb_and_never_a_hero_png(mock_head, tmp_path):
    FakePipeline(tmp_path / "cache", 0, mock_head).fill_demo(tmp_path / "demo")
    assert names(tmp_path / "demo") == ["head.glb"]
    assert (tmp_path / "demo" / "head.glb").read_bytes() == b"mock glb"


def test_fake_fill_without_a_mock_head_does_nothing(tmp_path):
    FakePipeline(tmp_path / "cache", 0, tmp_path / "missing.glb").fill_demo(tmp_path / "demo")
    assert not (tmp_path / "demo").exists()


def test_fake_fill_keeps_a_head_glb_that_is_already_there(mock_head, tmp_path):
    (tmp_path / "head.glb").write_bytes(b"old")
    FakePipeline(tmp_path / "cache", 0, mock_head).fill_demo(tmp_path)
    assert (tmp_path / "head.glb").read_bytes() == b"old"


class Filling(Stub):
    """A stub pipeline whose `fill_demo` records its call, can be held at `hold`, and can raise."""

    def __init__(self):
        super().__init__()
        self.worker, self.filled, self.hold, self.fill_error = None, [], None, None
        self.entered = threading.Event()

    def fill_demo(self, demo_dir):
        self.filled.append((demo_dir, self.worker.ready))  # `ready` as the worker thread sees it, right now
        self.entered.set()
        if self.hold:
            assert self.hold.wait(2)
        if self.fill_error:
            raise self.fill_error


@pytest.fixture
def filling(tmp_path):
    """(worker, store, stub). The worker is stopped at the end."""
    stub, store = Filling(), JobStore(tmp_path / "jobs")
    worker = stub.worker = Worker(Settings(pipeline="fake", data_dir=tmp_path), stub, store)
    yield worker, store, stub
    stub.warm.set(), stub.gate.set(), stub.hold and stub.hold.set()
    worker.stop()


def test_the_worker_fills_the_demo_folder_once_after_ready_and_a_job_waits_for_it(filling, tmp_path):
    worker, store, stub = filling
    stub.hold = threading.Event()
    worker.start()
    assert stub.entered.wait(2)
    a = go(worker, store, "a")
    assert worker.ready  # the API answers at once ...
    assert (store.get(a).status, stub.started) == ("queued", [])  # ... and the job waits for the fill
    stub.hold.set()
    assert worker.wait_idle(2) and store.get(a).status == "done"
    assert stub.filled == [(tmp_path / "demo", True)]  # once, with the demo folder, after `ready` was set


def test_a_fill_that_raises_is_logged_and_the_worker_stays_ready_and_runs_jobs(filling, caplog):
    worker, store, stub = filling
    stub.fill_error = RuntimeError("no assets")
    worker.start()
    a = go(worker, store, "a")
    assert worker.wait_idle(2) and worker.ready and store.get(a).status == "done"
    failures = [r for r in caplog.records if r.levelno == logging.ERROR and r.exc_info]
    assert [r.getMessage() for r in failures] == ["demo head failed"]


def test_a_failing_warmup_skips_the_fill(filling):
    worker, store, stub = filling
    stub.warmup_error = RuntimeError("no GPU")
    worker.start()
    go(worker, store, "a")
    assert worker.wait_idle(2) and not worker.ready  # the job failed; a fill would have come before it
    assert stub.filled == []
