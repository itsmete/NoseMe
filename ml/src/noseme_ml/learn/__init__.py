"""Fit settings learned on synthetic heads (#74). ``Fitter.load(learned=True)`` uses them; off by default.

The file holds the scalar ``FitConfig`` fields that differ from the hand-tuned ones and one trust weight per
landmark row (mean 1), keyed by the MediaPipe numbers of the rows. It is learned from FLAME renders, so it
lives in ``assets/learned/`` (gitignored), never in the repo. ``scripts/learn_fit_weights.py train`` makes it.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from noseme_ml.doctor import assets_dir

MAKE = "python scripts/learn_fit_weights.py train"


def learned_path() -> Path:
    """``assets/learned/fit_weights.json``, under ``NOSEME_ASSETS`` when that is set."""
    return assets_dir() / "learned" / "fit_weights.json"


def learned_settings(landmark_ids: np.ndarray, path: Path | None = None):
    """``(FitConfig, trust)`` from ``path`` (default ``learned_path()``). Refuses weights for other rows."""
    from noseme_ml.fit.multiview import FitConfig

    path = path or learned_path()
    if not path.is_file():
        raise FileNotFoundError(f"no learned fit settings at {path}: make them with `{MAKE}` (#74)")
    data = json.loads(path.read_text())
    if not np.array_equal(data["landmark_ids"], landmark_ids):
        raise ValueError(f"{path.name} was learned for other landmark rows than this embedding's")
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in data["config"].items()}
    return replace(FitConfig(), **config), np.asarray(data["trust"], dtype=np.float64)


def save_settings(config: dict, landmark_ids, trust, note: str, path: Path | None = None) -> Path:
    """Writes one key per line and each list on one line; returns the path written."""
    config = {k: np.round(v, 6).tolist() for k, v in config.items()}  # 0.0294, not 0.029399999999999996
    data = {"note": note, "config": config, "landmark_ids": [int(i) for i in landmark_ids],
            "trust": [round(float(t), 4) for t in trust]}  # fmt: skip
    path = path or learned_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n"
    )
    return path
