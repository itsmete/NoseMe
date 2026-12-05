"""The accuracy report of the synthetic set: percentiles in mm by condition, failed fits, worst heads.

Numpy and the standard library only. It reads the per-head CSV that ``python -m noseme_ml.eval.dataset run``
writes and prints Markdown, so the same text is the console report and the tables of ``docs/EVAL.md``.

Per head the CSV holds ``id``, ``failed`` (1 when the fitter refused the head), ``error`` (its message), the
conditions of the head (``CONDITIONS``) and its errors in mm: the vertex errors of the face and nose regions
and the nose measurements after a rigid alignment on the face (``MEASURES``), ``face_frame`` and
``nose_frame`` in the head frame with no alignment, ``size_error_pct`` (the fitted head size against the true
one) with the face and nose errors if that size were right (``SIZE_MEASURES``), and ``v3_<measure>`` for a
5-view head fitted again with its first 3 views only. A failed head has no errors and is left out of every
percentile.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MEASURES = ("face", "nose", "pronasale", "tip_projection", "alar_base_width")  # rigid alignment on the face
FRAME_MEASURES = ("face_frame", "nose_frame")  # the head frame as delivered, no alignment
SIZE_MEASURES = (
    "size_error_pct",
    "face_size_known",
    "nose_size_known",
)  # the size of the head, and the errors if it were known
SHOWN = (
    "face",
    "nose",
    "tip_projection",
    "alar_base_width",
    "size_error_pct",
)  # the measures of the breakdown tables
CONDITIONS = ("noise_px", "bias_mm", "pass_focal", "n_views", "size", "shape_sigma", "nose_distance_mm")
PAIRED = tuple(m for m in SHOWN if m in MEASURES)  # the measures that have a ``v3_`` twin
TEXT = ("error",)
PERCENTILES = (50, 90, 99)

Table = dict[str, np.ndarray]


def read_errors(path: Path) -> Table:
    """The per-head CSV as columns. Empty cells are NaN, ``error`` stays text."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        name: np.array([r[name] for r in rows])
        if name in TEXT
        else np.array([float(r[name]) if r[name] != "" else np.nan for r in rows])
        for name in rows[0]
    }


def stats(values: np.ndarray) -> dict[str, float]:
    """p50, p90, p99, max and mean of the finite values (linear interpolation, numpy's default)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return {f"p{p}": np.nan for p in PERCENTILES} | {"max": np.nan, "mean": np.nan}
    return {f"p{p}": float(np.percentile(v, p)) for p in PERCENTILES} | {
        "max": float(v.max()),
        "mean": float(v.mean()),
    }


@dataclass(frozen=True)
class Split:
    """How to cut the heads by one condition: by its own values (no ``edges``) or by bins of ``edges``."""

    title: str
    column: str
    edges: tuple[float, ...] = ()
    names: tuple[tuple[float, str], ...] = ()  # value -> label for a categorical condition


SPLITS = (
    Split("Landmark noise (px)", "noise_px"),
    Split("Landmark bias (mm)", "bias_mm"),
    Split("EXIF focal", "pass_focal", names=((1.0, "given"), (0.0, "not given"))),
    Split("Views", "n_views"),
    Split("Head size", "size", edges=(0.9, 0.95, 1.0, 1.05, 1.1)),
    Split("Shape spread (sigma)", "shape_sigma", edges=(1.0, 1.001, 1.5, 2.0)),
    Split("Distance of the true nose from the mean nose (mm, quartiles)", "nose_distance_mm"),
)


def groups(table: Table, split: Split) -> list[tuple[str, np.ndarray]]:
    """``(label, mask over the heads)`` for each group of ``split``; the distance split uses quartiles."""
    v = table[split.column]
    quartiles = split.column == "nose_distance_mm"
    if quartiles:
        edges = tuple(float(e) for e in np.percentile(v, [0, 25, 50, 75, 100]))  # exact; labels get rounded
    else:
        edges = split.edges
    if not edges:
        names = dict(split.names)
        return [(names.get(x, f"{x:g}"), v == x) for x in np.unique(v)]
    last = len(edges) - 2
    return [
        (
            f"{round(lo, 2) if quartiles else lo:g} to {round(hi, 2) if quartiles else hi:g}",
            (v >= lo) & ((v <= hi) if k == last else (v < hi)),  # the last bin includes its upper edge
        )
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True))
    ]


def _cell(values: np.ndarray) -> str:
    s = stats(values)
    return " / ".join(f"{s[k]:.2f}" for k in ("p50", "p90", "p99", "max"))


def _fitted(table: Table, mask: np.ndarray | None = None) -> np.ndarray:
    ok = table["failed"] == 0
    return ok if mask is None else ok & mask


def headline(table: Table) -> str:
    ok = _fitted(table)
    lines = ["| Measure (mm) | mean | p50 | p90 | p99 | max |", "|---|---|---|---|---|---|"]
    for name in (*MEASURES, *FRAME_MEASURES, *SIZE_MEASURES):
        s = stats(table[name][ok])
        lines.append(
            f"| {name} | " + " | ".join(f"{s[k]:.3f}" for k in ("mean", "p50", "p90", "p99", "max")) + " |"
        )
    return "\n".join(lines)


def breakdown(table: Table, split: Split) -> str:
    """One table: a row per group, a cell per measure of ``SHOWN`` as ``p50 / p90 / p99 / max`` in mm."""
    lines = [
        f"| {split.title} | heads | failed | " + " | ".join(SHOWN) + " |",
        "|---|---|---|" + "---|" * len(SHOWN),
    ]
    for label, mask in groups(table, split):
        ok = _fitted(table, mask)
        cells = " | ".join(_cell(table[m][ok]) for m in SHOWN)
        lines.append(f"| {label} | {int(mask.sum())} | {int((mask & ~ok).sum())} | {cells} |")
    return "\n".join(lines)


def views_pair(table: Table) -> str | None:
    """The same 5-view heads fitted with their first 3 views and with all 5 (``None`` if there are none).

    A 3-view refit that failed has no ``v3_`` errors: that head is left out of the comparison and counted.
    """
    five = _fitted(table) & (table["n_views"] == 5)
    both = five & np.isfinite(table["v3_face"])
    if not five.any():
        return None
    title = f"{int(both.sum())} heads with 5 views, {int((five & ~both).sum())} 3-view refits failed"
    lines = [
        f"| {title} | views | " + " | ".join(PAIRED) + " | 5 views better |",
        "|---|---|" + "---|" * (len(PAIRED) + 1),
    ]
    for label, prefix in (("first 3 of the 5", "v3_"), ("all 5", "")):
        lines.append(f"| | {label} | " + " | ".join(_cell(table[prefix + m][both]) for m in PAIRED) + " | |")
    better = " | ".join(f"{100 * np.mean(table[m][both] < table['v3_' + m][both]):.0f}%" for m in PAIRED)
    lines.append(f"| share of heads where 5 views have the smaller error | | {better} | |")
    return "\n".join(lines)


def failures(table: Table) -> str:
    bad = np.flatnonzero(table["failed"] == 1)
    if not len(bad):
        return "none"
    return "\n".join(f"- head {int(table['id'][i])}: {table['error'][i]}" for i in bad)


def worst(table: Table, k: int = 20, rank_by: str = "nose") -> str:
    """The ``k`` fitted heads with the largest ``rank_by`` error, with their conditions."""
    ok = np.flatnonzero(_fitted(table))
    top = ok[np.argsort(-table[rank_by][ok], kind="stable")[:k]]
    cols = ("noise_px", "bias_mm", "pass_focal", "n_views", "size", "shape_sigma", "nose_distance_mm")
    lines = [
        f"| head | {rank_by} | face | tip_projection | alar_base_width | " + " | ".join(cols) + " |",
        "|---|---|---|---|---|" + "---|" * len(cols),
    ]
    for i in top:
        values = " | ".join(f"{table[c][i]:g}" for c in cols)
        lines.append(
            f"| {int(table['id'][i])} | {table[rank_by][i]:.2f} | {table['face'][i]:.2f} | "
            f"{table['tip_projection'][i]:.2f} | {table['alar_base_width'][i]:.2f} | {values} |"
        )
    return "\n".join(lines)


def seconds(table: Table) -> str:
    s = stats(table["seconds"][_fitted(table)])
    return (
        f"Fit time per head (information, not a goal): p50 {s['p50']:.3f} s, "
        f"p90 {s['p90']:.3f} s, max {s['max']:.3f} s"
    )


def report(table: Table, k: int = 20, rank_by: str = "nose") -> str:
    """The whole report as Markdown."""
    n, bad = len(table["id"]), int((table["failed"] == 1).sum())
    parts = [
        f"{n} heads, {bad} failed fits. Errors in mm, failed fits left out. Cells: p50 / p90 / p99 / max.",
        "## All heads\n\n" + headline(table),
        *(f"## {s.title}\n\n" + breakdown(table, s) for s in SPLITS),
    ]
    if pair := views_pair(table):
        parts.append("## 3 views against 5 views, same heads\n\n" + pair)
    parts += [
        f"## Failed fits\n\n{failures(table)}",
        f"## The {k} worst heads by {rank_by}\n\n" + worst(table, k, rank_by),
    ]
    return "\n\n".join([*parts, seconds(table)])
