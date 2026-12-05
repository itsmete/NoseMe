"""``report.json`` and the rows of ``docs/EVAL.md`` from a finished run. Numbers only, no torch."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from noseme_ml.eval.metrics import Stat

# (column, which errors, alignment, measure): the cells that follow ``heads`` in a row of docs/EVAL.md.
MEASURES = (
    ("face rigid", "errors", "rigid", "face"),
    ("nose rigid", "errors", "rigid", "nose"),
    ("face none", "errors", "none", "face"),
    ("nose none", "errors", "none", "nose"),
    ("pronasale rigid", "errors", "rigid", "pronasale"),
    ("tip projection rigid", "errors", "rigid", "tip_projection"),
    ("alar width rigid", "errors", "rigid", "alar_base_width"),
    ("face rigid, true scale", "errors_true_scale", "rigid", "face"),
    ("nose rigid, true scale", "errors_true_scale", "rigid", "nose"),
    ("face none, true scale", "errors_true_scale", "none", "face"),
    ("nose none, true scale", "errors_true_scale", "none", "nose"),
)
COLUMNS = ("tag", "fitter", "views", "seed", "heads (failed)", *(m[0] for m in MEASURES), "scale", "fit s")


def report(result, tag: str, fitter: str, seed: int, views: tuple[str, ...]) -> dict:
    """What ``runs/eval/<tag>/report.json`` holds: the run's settings and every number, in mm and seconds."""
    numbers = asdict(result)
    return {
        "tag": tag, "set": "synth", "fitter": fitter, "seed": seed, "views": list(views),
        "n_heads": numbers["n_heads"], "n_failed": numbers["n_failed"],
        "errors_mm": numbers["errors"], "errors_true_scale_mm": numbers["errors_true_scale"],
        "scale": numbers["scale"], "fit_seconds": numbers["seconds"],
    }  # fmt: skip


def cell(stat: Stat, digits: int = 2) -> str:
    return " / ".join(f"{v:.{digits}f}" for v in (stat.mean, stat.median, stat.p95))


def table_row(result, tag: str, fitter: str, seed: int, views: tuple[str, ...]) -> str:
    cells = [tag, fitter, str(len(views)), str(seed), f"{result.n_heads} ({result.n_failed})"]
    cells += [cell(getattr(result, which)[align][measure]) for _, which, align, measure in MEASURES]
    cells += [cell(result.scale, 3), cell(result.seconds, 3)]
    return "| " + " | ".join(cells) + " |"


def update_table(path: Path, tag: str, row: str) -> None:
    """Put ``row`` at the end of the table in ``path``, or in place of the row of the same tag."""
    lines = path.read_text().rstrip("\n").split("\n")
    lines = [row if line.startswith(f"| {tag} |") else line for line in lines]
    if row not in lines:
        lines.append(row)
    path.write_text("\n".join(lines) + "\n")
