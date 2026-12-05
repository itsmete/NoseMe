import json
import subprocess
import sys
from pathlib import Path

import pytest

from noseme_api.pipeline import get_pipeline
from noseme_api.pipeline.base import REQUIRED, SLOTS, STAGES, PhotoRejectedError
from noseme_api.settings import Settings

# The fake never reads the files, so the paths are invented.
ALL = {slot: Path(f"{slot}.jpg") for slot in SLOTS}
EXPECTED_FILES = {"head.glb", "head.obj", "head.mtl", "texture.png", "tools.json", "landmarks.json",
                  "views.json", "report.json"}  # fmt: skip
MISSING_TEXT = {  # docs/ML_INTERFACE.md section 8 with {view} as in ml/tests/test_qc_messages.py
    "front": "Zorunlu fotoğraf eksik: ön.",
    "right45": "Zorunlu fotoğraf eksik: sağ çapraz (45°).",
    "left45": "Zorunlu fotoğraf eksik: sol çapraz (45°).",
}


def fake(tmp_path, seconds=0.0):
    return get_pipeline(Settings(pipeline="fake", fake_seconds=seconds, data_dir=tmp_path / "data"))


def without(*slots):
    return {slot: None if slot in slots else path for slot, path in ALL.items()}


@pytest.fixture(scope="module")
def job(tmp_path_factory):
    """Two jobs on one pipeline with 0 seconds: the progress calls of the first, both output folders."""
    root = tmp_path_factory.mktemp("fake")
    pipeline = fake(root)
    calls = []
    pipeline.reconstruct(ALL, root / "first", lambda stage, fraction: calls.append((stage, fraction)))
    cache_time = (root / "data" / "fake_cache" / "head.glb").stat().st_mtime_ns
    pipeline.reconstruct(ALL, root / "second", lambda stage, fraction: None)
    return root, calls, cache_time


@pytest.mark.parametrize("gaps", [(), ("front",), ("right45", "left45"), REQUIRED])
def test_check_photos_gives_one_entry_per_filled_slot_and_an_error_per_empty_required_slot(
    tmp_path, check_schema, gaps
):
    qc = fake(tmp_path).check_photos(without(*gaps, "video", "left90"))
    check_schema("qc", qc)
    assert [p["view"] for p in qc["photos"]] == [s for s in SLOTS if s not in (*gaps, "video", "left90")]
    assert all(p["face_found"] for p in qc["photos"])
    assert qc["ok"] is (not gaps)
    assert [(w["code"], w["severity"], w["view"], w["message"]) for w in qc["warnings"]] == [
        ("missing_photo", "error", slot, MISSING_TEXT[slot]) for slot in gaps
    ]


def test_check_photos_gives_each_extra_an_entry_with_its_place_and_extras_never_block(tmp_path, check_schema):
    qc = fake(tmp_path).check_photos({**ALL, "extras": [Path("b.jpg"), Path("a.png")]})
    check_schema("qc", qc)
    assert [(p["view"], p.get("extra_index")) for p in qc["photos"][-3:]] == [
        ("video", None), ("extra", 0), ("extra", 1)
    ]  # fmt: skip
    assert qc["ok"] is True


@pytest.mark.parametrize("gaps", [("front",), ("front", "right45", "left45")])
def test_reconstruct_refuses_an_empty_required_slot_and_writes_nothing(tmp_path, gaps):
    with pytest.raises(PhotoRejectedError) as raised:
        fake(tmp_path).reconstruct(without(*gaps), tmp_path / "out", lambda stage, fraction: pytest.fail())
    assert [w["view"] for w in raised.value.qc["warnings"]] == list(gaps)
    assert raised.value.qc["ok"] is False
    assert not (tmp_path / "out").exists()


def test_reconstruct_writes_every_file_of_the_output_folder(job):
    root, _, _ = job
    assert {p.name for p in (root / "first").iterdir()} == EXPECTED_FILES
    assert (root / "first" / "head.glb").read_bytes()[:4] == b"glTF"
    assert (root / "first" / "texture.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("name", ["tools", "landmarks", "views", "report"])
def test_every_json_file_fits_its_schema(job, check_schema, name):
    check_schema(name, json.loads((job[0] / "first" / f"{name}.json").read_text("utf-8")))


def test_the_mtl_names_the_texture_file_and_the_obj_names_the_mtl(job):
    first = job[0] / "first"
    assert "map_Kd texture.png" in (first / "head.mtl").read_text("utf-8")
    assert "mtllib head.mtl" in (first / "head.obj").read_text("utf-8")


def test_stages_come_in_order_and_each_goes_from_0_to_1_without_going_down(job):
    calls = job[1]
    assert [stage for stage in dict.fromkeys(s for s, _ in calls)] == list(STAGES)
    for stage in STAGES:
        fractions = [f for s, f in calls if s == stage]
        assert (fractions[0], fractions[-1]) == (0, 1)
        assert fractions == sorted(fractions)


def test_the_head_is_made_once_per_process_and_copied_for_each_job(job):
    root, _, cache_time = job
    assert (root / "data" / "fake_cache" / "head.glb").stat().st_mtime_ns == cache_time
    assert (root / "second" / "head.glb").read_bytes() == (root / "first" / "head.glb").read_bytes()


@pytest.mark.parametrize("seconds", [0, 3.5, 20])
def test_progress_is_spread_over_the_seconds_with_a_call_every_second_at_most(tmp_path, monkeypatch, seconds):
    sleeps = []
    monkeypatch.setattr("noseme_api.pipeline.fake.time.sleep", sleeps.append)
    fake(tmp_path, seconds).reconstruct(ALL, tmp_path / "out", lambda stage, fraction: None)
    assert sum(sleeps) == pytest.approx(seconds)  # 0 seconds: no sleep at all
    assert max(sleeps, default=0) <= 1


def test_a_raising_on_progress_stops_the_job_at_once_and_the_same_exception_comes_out(tmp_path):
    cancel, calls = RuntimeError("cancel"), []

    def on_progress(stage, fraction):
        calls.append(stage)
        if len(calls) == 3:
            raise cancel

    with pytest.raises(RuntimeError) as raised:
        fake(tmp_path).reconstruct(ALL, tmp_path / "out", on_progress)
    assert raised.value is cancel
    assert len(calls) == 3  # no call after the raise
    assert not (tmp_path / "out").exists()  # cancelled before the export stage


def test_building_the_app_in_fake_mode_makes_no_head_and_loads_neither_torch_nor_mediapipe(tmp_path):
    code = (
        "import sys; from noseme_api.app import create_app; from noseme_api.settings import Settings; "
        f"app = create_app(Settings(pipeline='fake', data_dir={str(tmp_path / 'data')!r})); "
        "app.state.pipeline.check_photos({}); "
        "sys.exit(any(m in sys.modules for m in ('torch', 'mediapipe', 'cv2')))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    assert not (tmp_path / "data").exists()  # the demo head is made at the first reconstruct
