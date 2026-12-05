"""Self-test for intake.py. Invented solid-color images only: no real faces (RULES.md 5)."""

import json
import shutil
import subprocess

import pytest

Image = pytest.importorskip("PIL.Image")
intake = pytest.importorskip("intake")  # pytest puts this folder on sys.path

GPS = {1: "N", 2: (41.0, 1.0, 2.0), 3: "E", 4: (29.0, 3.0, 4.0)}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, "DATA_ROOT", tmp_path / "data")
    raw = tmp_path / "data" / "raw" / "dump"
    raw.mkdir(parents=True)
    return tmp_path / "data" / "dev" / "p01", raw


def photo(path, size=(300, 200), orientation=1, fmt="JPEG"):
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x8769] = {0xA405: 26, 0x920A: 5.1}  # 35 mm focal 26, real focal 5.1 mm
    exif[0x8825] = GPS
    Image.new("RGB", size, (200, 30, 30)).save(path, fmt, exif=exif)


def run(raw, *extra, person="p01", consent=True, **views):
    argv = ["--src", str(raw), "--person", person, *(["--consent"] if consent else [])]
    for view, name in views.items():
        argv += [f"--{view}", name]
    return intake.main([*argv, *extra])


def test_rotation_is_applied(env):
    out, raw = env
    photo(raw / "a.jpg", size=(300, 200), orientation=6)  # stored wide, shown tall
    assert run(raw, front="a.jpg") == 0
    assert Image.open(out / "front.jpg").size == (200, 300)


def test_gps_and_all_other_exif_are_gone(env):
    out, raw = env
    photo(raw / "a.jpg")
    assert Image.open(raw / "a.jpg").getexif().get_ifd(0x8825) == GPS  # the input has GPS
    assert run(raw, front="a.jpg") == 0
    assert len(Image.open(out / "front.jpg").getexif()) == 0


def test_focal_and_original_size_are_kept_in_meta(env):
    out, raw = env
    photo(raw / "a.jpg", size=(300, 200), orientation=6)
    run(raw, front="a.jpg")
    meta = json.loads((out / "meta.json").read_text())
    front = meta["photos"]["front"]
    assert (front["focal_35mm"], front["focal_mm"]) == (26, 5.1)
    assert front["original_size"] == [200, 300]  # after rotation, before downscale
    assert (front["file"], front["declared_view"], meta["consent"]) == ("a.jpg", "front", True)
    assert "41" not in json.dumps(meta)  # no GPS value leaked into meta


@pytest.mark.parametrize(
    ("size", "expected"),
    [((4000, 3000), (2048, 1536)), ((3000, 4000), (1536, 2048)), ((300, 200), (300, 200))],
)
def test_long_side_is_at_most_2048_and_small_photos_stay(env, size, expected):
    out, raw = env
    photo(raw / "a.jpg", size=size)
    run(raw, front="a.jpg")
    assert Image.open(out / "front.jpg").size == expected


@pytest.mark.parametrize("path", ["elsewhere", "data/../elsewhere"])
def test_out_outside_data_is_refused(env, tmp_path, capsys, path):
    _, raw = env
    photo(raw / "a.jpg")
    assert run(raw, "--out", str(tmp_path / path), front="a.jpg") == 2
    assert not (tmp_path / "elsewhere").exists()
    assert "outside" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad",
    [{"person": "ali"}, {"person": "p1"}, {"person": "../p01"}, {"consent": False}],
    ids=["a name", "too short a code", "a path", "no consent"],
)
def test_refused_requests_write_nothing(env, bad):
    out, raw = env
    photo(raw / "a.jpg")
    assert run(raw, front="a.jpg", **bad) == 2
    assert not out.parent.exists()


def test_second_run_adds_a_view_and_keeps_the_rest(env):
    out, raw = env
    photo(raw / "a.jpg")
    photo(raw / "b.jpg")
    run(raw, "--taken-by", "MC", "--consent-date", "2026-12-05", front="a.jpg")
    assert run(raw, consent=False, right45="b.jpg") == 0  # consent is already on record
    meta = json.loads((out / "meta.json").read_text())
    assert list(meta["photos"]) == ["front", "right45"]
    assert (meta["taken_by"], meta["consent_date"]) == ("MC", "2026-12-05")


def test_heic_becomes_jpeg(env):
    pytest.importorskip("pillow_heif")
    out, raw = env
    photo(raw / "a.heic", fmt="HEIF")
    assert run(raw, front="a.heic") == 0
    saved = Image.open(out / "front.jpg")
    assert saved.format == "JPEG" and len(saved.getexif()) == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_video_location_and_audio_are_removed(env):
    out, raw = env
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1"]
    cmd += ["-f", "lavfi", "-i", "anullsrc", "-shortest", "-metadata", "location=+41.0+029.0/"]
    subprocess.run([*cmd, str(raw / "v.mp4")], check=True)
    assert b"loci" in (raw / "v.mp4").read_bytes()  # the input has a location atom
    assert run(raw, video="v.mp4") == 0
    data = (out / "video.mp4").read_bytes()
    assert b"loci" not in data and b"mp4a" not in data
