"""`python -m noseme_api.purge` (docs/API.md section 3.6)."""

import pytest

from noseme_api import purge

FOLDERS = ["captures", "jobs", "fake_cache"]  # written out again on purpose


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data dir with the 3 folders of the API, a demo folder, another folder (a file in each) and a file."""
    for name in [*FOLDERS, "other", "demo"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.bin").write_bytes(b"x")
    (tmp_path / "demo" / "head.glb").write_bytes(b"invented head")  # section 3.7: never deleted
    (tmp_path / "stranger.txt").write_text("keep me", "utf-8")
    monkeypatch.setenv("NOSEME_DATA_DIR", str(tmp_path))
    return tmp_path


def test_purge_deletes_the_three_folders_keeps_the_rest_and_a_second_run_finds_nothing(data, capsys):
    purge.main()
    assert sorted(path.name for path in data.iterdir()) == ["demo", "other", "stranger.txt"]
    assert (data / "other" / "x.bin").is_file() and (data / "stranger.txt").read_text("utf-8") == "keep me"
    assert (data / "demo" / "head.glb").read_bytes() == b"invented head"
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [f"deleted {data / name}" for name in FOLDERS]
    assert len(lines) == 4 and "Stop the API" in lines[3]
    purge.main()
    assert capsys.readouterr().out.splitlines()[0] == f"nothing to delete in {data}"


def test_purge_with_a_bad_setting_exits_with_the_server_message_and_deletes_nothing(data, monkeypatch):
    monkeypatch.setenv("NOSEME_RETENTION_H", "0")
    with pytest.raises(SystemExit, match=r"noseme_api: bad setting\. NOSEME_RETENTION_H"):
        purge.main()
    assert all((data / name).is_dir() for name in FOLDERS)
