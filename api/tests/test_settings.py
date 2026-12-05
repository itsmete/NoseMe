from pathlib import Path

import pytest
from pydantic import ValidationError

from noseme_api.__main__ import main
from noseme_api.settings import Settings, SettingsError


def test_defaults_are_those_of_section_5_of_the_contract():
    assert Settings.from_env({}).model_dump() == {
        "port": 8000, "pipeline": "real", "fake_seconds": 6.0, "data_dir": Path("data"),
        "photo_max_mb": 20, "video_max_mb": 100, "video_max_s": 15, "poll_ms": 500,
        "job_timeout_s": 600, "queue_max": 4, "captures_max": 50, "retention_h": 12,
        "demo_dir": Path("data/demo"), "web_dist": Path("web/dist"), "cors_origins": (),
    }


def test_environment_overrides_every_setting():
    env = {
        "PORT": "9000", "NOSEME_PIPELINE": "fake", "NOSEME_FAKE_SECONDS": "0.5", "NOSEME_DATA_DIR": "/srv/x",
        "NOSEME_PHOTO_MAX_MB": "10", "NOSEME_VIDEO_MAX_MB": "50", "NOSEME_VIDEO_MAX_S": "8",
        "NOSEME_POLL_MS": "250", "NOSEME_JOB_TIMEOUT_S": "300", "NOSEME_QUEUE_MAX": "0",
        "NOSEME_CAPTURES_MAX": "5", "NOSEME_RETENTION_H": "2", "NOSEME_WEB_DIST": "/srv/web",
        "NOSEME_DEMO_DIR": "/srv/demo", "NOSEME_CORS_ORIGINS": "http://localhost:5173, http://a.test,",
    }
    assert Settings.from_env(env).model_dump() == {
        "port": 9000, "pipeline": "fake", "fake_seconds": 0.5, "data_dir": Path("/srv/x"),
        "photo_max_mb": 10, "video_max_mb": 50, "video_max_s": 8, "poll_ms": 250,
        "job_timeout_s": 300, "queue_max": 0, "captures_max": 5, "retention_h": 2,
        "demo_dir": Path("/srv/demo"), "web_dist": Path("/srv/web"),
        "cors_origins": ("http://localhost:5173", "http://a.test"),
    }


def test_the_demo_dir_follows_the_data_dir_when_it_is_not_set_or_empty():
    for env in ({"NOSEME_DATA_DIR": "/srv/x"}, {"NOSEME_DATA_DIR": "/srv/x", "NOSEME_DEMO_DIR": ""}):
        assert Settings.from_env(env).demo_dir == Path("/srv/x/demo")


@pytest.mark.parametrize(
    ("name", "value"),
    [("PORT", "abc"), ("PORT", "70000"), ("NOSEME_PIPELINE", "gpu"), ("NOSEME_POLL_MS", "50"),
     ("NOSEME_PHOTO_MAX_MB", "0"), ("NOSEME_VIDEO_MAX_S", "1.5"), ("NOSEME_FAKE_SECONDS", "nan")],
)
def test_a_bad_value_is_refused_and_the_message_names_the_variable_and_the_value(name, value):
    with pytest.raises(SettingsError, match=f"{name}: .*got '{value}'"):
        Settings.from_env({name: value})


def test_start_stops_with_a_clear_english_message_on_a_bad_value(monkeypatch):
    monkeypatch.setenv("PORT", "abc")
    with pytest.raises(SystemExit, match=r"PORT: Input should be a valid integer.*got 'abc'"):
        main()


def test_settings_cannot_be_changed_after_they_are_read():
    with pytest.raises(ValidationError):
        Settings().port = 1
