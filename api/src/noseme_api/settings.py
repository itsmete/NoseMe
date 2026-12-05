"""Settings from the environment (docs/API.md section 5): one frozen object, read once at start."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class SettingsError(ValueError):
    """An environment variable has a bad value. The message names it."""


class Settings(BaseModel):
    """Each field is read from the variable NOSEME_<FIELD> (`port` from PORT). Defaults are the contract's."""

    model_config = ConfigDict(frozen=True)

    port: int = Field(8000, ge=1, le=65535)
    pipeline: Literal["real", "fake"] = "real"
    fake_seconds: float = Field(6.0, ge=0)
    data_dir: Path = Path("data")
    photo_max_mb: int = Field(20, ge=1)
    video_max_mb: int = Field(100, ge=1)
    video_max_s: int = Field(15, ge=1)
    poll_ms: int = Field(500, ge=100)  # the minimum of api_limits.schema.json
    job_timeout_s: int = Field(600, ge=1)
    queue_max: int = Field(4, ge=0)
    captures_max: int = Field(50, ge=1)
    retention_h: int = Field(12, ge=1)
    # DECISION: `exclude` keeps it out of model_dump, so the exact dumps in test_settings.py stay as they are
    demo_dir: Path = Field(Path("data/demo"), exclude=True)  # filled from data_dir below when not set
    web_dist: Path = Path("web/dist")
    cors_origins: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def default_demo_dir(cls, data):
        # CASE: NOSEME_DEMO_DIR not set, or empty: the folder is <data_dir>/demo
        if isinstance(data, dict) and not data.get("demo_dir"):
            data = {**data, "demo_dir": Path(data.get("data_dir", "data")) / "demo"}
        return data

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value):  # "http://a, http://b" -> ("http://a", "http://b")
        return [o.strip() for o in value.split(",") if o.strip()] if isinstance(value, str) else value

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        mine = {k: v for k, v in env.items() if k == "PORT" or k.startswith("NOSEME_")}
        found = {k.removeprefix("NOSEME_").lower(): v for k, v in mine.items()}  # NOSEME_POLL_MS -> poll_ms
        try:
            return cls.model_validate(found)
        except ValidationError as error:
            raise SettingsError("; ".join(_describe(e) for e in error.errors())) from None


def _describe(problem: dict) -> str:
    field = problem["loc"][0]
    name = "PORT" if field == "port" else "NOSEME_" + field.upper()
    return f"{name}: {problem['msg']} (got {problem['input']!r})"
