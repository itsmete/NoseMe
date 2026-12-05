"""Fit settings learned on synthetic heads (#74). ``Fitter.load(learned=True)`` uses them; off by default.

``fit_weights.json`` holds the scalar ``FitConfig`` fields that differ from the hand-tuned ones and one trust
weight per landmark row (mean 1), keyed by the MediaPipe numbers of the rows. Synthetic data only.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

LEARNED = Path(__file__).with_name("fit_weights.json")


def learned_settings(landmark_ids: np.ndarray, path: Path | None = None):
    """``(FitConfig, trust)`` from ``path`` (default ``LEARNED``). Refuses weights made for other rows."""
    from noseme_ml.fit.multiview import FitConfig

    path = path or LEARNED
    data = json.loads(path.read_text())
    if not np.array_equal(data["landmark_ids"], landmark_ids):
        raise ValueError(f"{path.name} was learned for other landmark rows than this embedding's")
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in data["config"].items()}
    return replace(FitConfig(), **config), np.asarray(data["trust"], dtype=np.float64)


def save_settings(config: dict, landmark_ids, trust, note: str, path: Path | None = None) -> None:
    """One key per line and each list on one line, so the file stays small in a diff."""
    config = {k: np.round(v, 6).tolist() for k, v in config.items()}  # 0.0294, not 0.029399999999999996
    data = {"note": note, "config": config, "landmark_ids": [int(i) for i in landmark_ids],
            "trust": [round(float(t), 4) for t in trust]}  # fmt: skip
    (path or LEARNED).write_text(
        "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n"
    )
