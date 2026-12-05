"""A stored set of synthetic FLAME heads with known truth: generate, save, load.

``python -m noseme_ml.eval.dataset make --heads 5000 --seed 0 --out data/synth/v1`` writes two files:
``manifest.json`` (seed, counts, conditions, code version) and ``heads.npz``. The set keeps only what cannot
be rebuilt: per head the FLAME coefficients, the cameras and the noisy 2D landmarks of each view. The vertices
are rebuilt from the coefficients on load, so 5000 heads take about 100 MB. The set is FLAME-derived data:
it lives under ``data/`` (gitignored), never in Git, a PR or an issue.

Head ``i`` depends on ``(seed, i)`` only. The discrete conditions go round in a fixed order of 24 cells
(3 noise levels x 2 biases x focal known or not x 3 or 5 views), so any prefix of the set is balanced; head
size and the shape spread are drawn from the head's own random stream.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from noseme_ml.eval.harness import (
    BASE_VIEWS,
    DISTANCE_MM,
    FOCAL_35MM,
    PROFILE_VIEWS,
    VIEW_AZIMUTH,
    FitFn,
    Head,
    World,
)
from noseme_ml.eval.metrics import alar_base_width, aligned, tip_projection
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.synthetic import Scene, render_scene

FORMAT = 1
VIEWS = (*BASE_VIEWS, *PROFILE_VIEWS)  # a head with 3 views has the first three
NOISE_PX, BIAS_MM, VIEW_COUNTS = (0.5, 1.5, 3.0), (0.0, 1.0), (3, 5)
SIZE_RANGE, SPREAD_SHARE, SPREAD_MAX = (0.9, 1.1), 1 / 3, 2.0  # a third of the heads have wider shapes
N_SHAPE, IMAGE_SIZE, N_LANDMARKS = 100, (1000, 1333), 478  # the true heads use the first 100 shape PCs
FILES = ("manifest.json", "heads.npz")


@dataclass(frozen=True)
class Condition:
    noise_px: float
    bias_mm: float
    pass_focal: bool  # the EXIF focal is given to the fitter
    n_views: int
    size: float
    shape_sigma: float  # the true shape coefficients are drawn from N(0, sigma^2)


CONDITION_FIELDS = tuple(Condition.__dataclass_fields__)


def condition_of(rng: np.random.Generator, i: int) -> Condition:
    """Head ``i``'s conditions: cell ``i % 24`` for the discrete ones, then ``rng`` for size and spread."""
    cell = i % (len(NOISE_PX) * len(BIAS_MM) * 2 * len(VIEW_COUNTS))
    cell, noise = divmod(cell, len(NOISE_PX))
    cell, bias = divmod(cell, len(BIAS_MM))
    cell, focal = divmod(cell, 2)
    size = float(rng.uniform(*SIZE_RANGE))
    wide = rng.random() < SPREAD_SHARE
    sigma = float(rng.uniform(1.0, SPREAD_MAX)) if wide else 1.0
    return Condition(NOISE_PX[noise], BIAS_MM[bias], focal == 0, VIEW_COUNTS[cell], size, sigma)


def nose_distance(truth: np.ndarray, mean: np.ndarray, face: np.ndarray, nose: np.ndarray) -> float:
    """How far a head's nose is from the mean nose (mm): mean vertex distance over ``nose``, after the mean
    head is moved rigidly onto the truth on ``face``. Both heads are ``(V, 3)``, the truth at size 1."""
    moved = aligned(mean, truth, "rigid", face)
    return float(np.linalg.norm(moved[nose] - truth[nose], axis=-1).mean())


def make_scene(world: World, seed: int, i: int) -> tuple[Scene, Condition]:
    """The photos of head ``i``: its conditions and ``render_scene``. Depends on ``(seed, i)`` only."""
    rng = np.random.default_rng([seed, i])
    cond = condition_of(rng, i)
    scene = render_scene(
        world.model,
        world.eyeballs,
        rng,
        azimuths=tuple(VIEW_AZIMUTH[v] for v in VIEWS[: cond.n_views]),
        noise_px=cond.noise_px,
        bias_mm=cond.bias_mm,
        pass_focal=cond.pass_focal,
        size=cond.size,
        n_shape=N_SHAPE,
        shape_sigma=cond.shape_sigma,
        image_size=IMAGE_SIZE,
        distance=DISTANCE_MM,
        focal_35mm=FOCAL_35MM,
    )
    return scene, cond


@dataclass
class SynthSet:
    """The stored arrays. A head with 3 views has NaN in the cameras and landmarks of its last two."""

    manifest: dict
    shape: np.ndarray  # (N, K) true identity coefficients, float64
    expression: np.ndarray  # (N, E) float64
    rotation: np.ndarray  # (N, 5, 3, 3) true head-to-camera
    translation: np.ndarray  # (N, 5, 3)
    landmarks: np.ndarray  # (N, 5, 478, 2) float32 pixels, as MediaPipe would report them
    conditions: dict[str, np.ndarray]  # per head: the fields of ``Condition`` and ``nose_distance_mm``

    def __len__(self) -> int:
        return len(self.shape)

    def scene(self, i: int, world: World) -> Scene:
        """Head ``i`` as ``render_scene`` made it: photos as stored, vertices rebuilt from the shape."""
        cond = {k: v[i] for k, v in self.conditions.items()}
        n = int(cond["n_views"])
        model = world.model
        dtype, dev = model.dtype, model.mean.device
        shape = torch.zeros(model.shape_basis.shape[0], dtype=dtype, device=dev)
        shape[: self.shape.shape[1]] = torch.as_tensor(self.shape[i], dtype=dtype, device=dev)
        expression = torch.zeros(model.expr_basis.shape[0], dtype=dtype, device=dev)
        expression[: self.expression.shape[1]] = torch.as_tensor(self.expression[i], dtype=dtype, device=dev)
        views = []
        for v in range(n):
            points = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
            points[:, :2] = self.landmarks[i, v]
            focal = self.manifest["focal_35mm"] if cond["pass_focal"] else None
            views.append(ViewObservation(points, tuple(self.manifest["image_size"]), focal))
        vertices = model.vertices(shape, expression).cpu().numpy() * float(cond["size"])
        return Scene(views, shape, expression, vertices, self.rotation[i, :n], self.translation[i, :n])


def code_version() -> str:
    """The Git commit of this code, with ``+dirty`` if files are changed. ``unknown`` outside a checkout."""
    here = Path(__file__).parent

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip() + (
            "+dirty" if git("status", "--porcelain", "--", ".").strip() else ""
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def generate(world: World, n: int, seed: int = 0, progress=None) -> SynthSet:
    """``n`` heads. ``progress(done)`` is called now and then."""
    model = world.model
    k, e = min(N_SHAPE, model.shape_basis.shape[0]), model.expr_basis.shape[0]
    shape, expression = np.zeros((n, k)), np.zeros((n, e))
    rotation, translation = np.full((n, 5, 3, 3), np.nan), np.full((n, 5, 3), np.nan)
    landmarks = np.full((n, 5, N_LANDMARKS, 2), np.nan, dtype=np.float32)
    cond = {f: [] for f in (*CONDITION_FIELDS, "nose_distance_mm")}
    mean, face, nose = world.mean_head, world.regions["face"], world.regions["nose"]
    for i in range(n):
        scene, c = make_scene(world, seed, i)
        shape[i], expression[i] = scene.shape[:k].cpu().numpy(), scene.expression.cpu().numpy()
        for v, view in enumerate(scene.views):
            landmarks[i, v] = view.landmarks_px[:, :2]
        rotation[i, : len(scene.views)], translation[i, : len(scene.views)] = (
            scene.rotation,
            scene.translation,
        )
        for f in CONDITION_FIELDS:
            cond[f].append(getattr(c, f))
        cond["nose_distance_mm"].append(
            nose_distance(world.to_frame(scene.vertices / c.size), mean, face, nose)
        )
        if progress and (i + 1) % 250 == 0:
            progress(i + 1)
    manifest = {
        "format": FORMAT,
        "heads": n,
        "seed": seed,
        "code_version": code_version(),
        "views": list(VIEWS),
        "image_size": list(IMAGE_SIZE),
        "distance_mm": DISTANCE_MM,
        "focal_35mm": FOCAL_35MM,
        "n_shape": k,
        "conditions": {
            "noise_px": list(NOISE_PX),
            "bias_mm": list(BIAS_MM),
            "pass_focal": [True, False],
            "n_views": list(VIEW_COUNTS),
            "size": list(SIZE_RANGE),
            "shape_sigma": {"share_wide": SPREAD_SHARE, "range": [1.0, SPREAD_MAX]},
            "cell_order": "head i: cell i % 24 = noise + 3 * (bias + 2 * (focal_not_given + 2 * views))",
        },
        "torch": torch.__version__,
        "device": str(model.mean.device),
    }
    arrays = {f: np.array(v) for f, v in cond.items()}
    return SynthSet(manifest, shape, expression, rotation, translation, landmarks, arrays)


def save(data: SynthSet, out: Path, force: bool = False) -> None:
    out = Path(out)
    if (out / "manifest.json").exists() and not force:
        raise FileExistsError(f"{out} already holds a set; pass --force to replace it")
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "shape": data.shape, "expression": data.expression, "rotation": data.rotation,
        "translation": data.translation, "landmarks": data.landmarks,
        **{f"cond_{k}": v for k, v in data.conditions.items()},
    }  # fmt: skip
    np.savez(out / "heads.npz", **arrays)
    (out / "manifest.json").write_text(json.dumps(data.manifest, indent=2) + "\n")


def load(path: Path) -> SynthSet:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError(f"set format {manifest['format']}, this code reads {FORMAT}")
    with np.load(path / "heads.npz") as z:
        cond = {k[5:]: z[k] for k in z.files if k.startswith("cond_")}
        return SynthSet(
            manifest, z["shape"], z["expression"], z["rotation"], z["translation"], z["landmarks"], cond
        )


MEASURES = ("face", "nose", "pronasale", "tip_projection", "alar_base_width", "face_frame", "nose_frame")
EXTRA = ("size_error_pct", "face_size_known", "nose_size_known")
RIGID = MEASURES[:5]  # after a rigid alignment on the face region; the last two in the head frame as it is
COLUMNS = (
    ("id", "failed", "error", "seconds", "scale", *CONDITION_FIELDS, "nose_distance_mm")
    + MEASURES
    + EXTRA
    + tuple(f"v3_{m}" for m in RIGID)
)


def head_errors(pred: np.ndarray, truth: np.ndarray, world: World) -> dict[str, float]:
    """Errors (mm) of one head ``(V, 3)``: the mean vertex error of the face and nose regions, the pronasale
    distance and the tip projection and alar width errors, all after a rigid alignment on the face region,
    and the face and nose regions again in the head frame with no alignment."""
    face, nose, lm = world.regions["face"], world.regions["nose"], world.nose
    moved = aligned(pred, truth, "rigid", face)
    near, frame = np.linalg.norm(moved - truth, axis=-1), np.linalg.norm(pred - truth, axis=-1)
    return {
        "face": near[face].mean(),
        "nose": near[nose].mean(),
        "pronasale": near[lm.pronasale],
        "tip_projection": abs(tip_projection(moved, lm) - tip_projection(truth, lm)),
        "alar_base_width": abs(alar_base_width(moved, lm) - alar_base_width(truth, lm)),
        "face_frame": frame[face].mean(),
        "nose_frame": frame[nose].mean(),
    }


def run(world: World, data: SynthSet, fit: FitFn, limit: int | None = None, progress=None) -> list[dict]:
    """Fit every head and score it: one row per head, keyed by ``COLUMNS``. A refused fit is a failed row.

    A head with 5 views is fitted a second time with its first 3 (``v3_*``), to see what the profiles buy.
    """
    n = len(data) if limit is None else min(limit, len(data))
    with contextlib.suppress(Exception):  # CUDA start-up is not the cost of a head
        fit(data.scene(0, world).views)
    rows = []
    for i in range(n):
        scene = data.scene(i, world)
        truth = world.to_frame(scene.vertices)
        row = dict.fromkeys(COLUMNS, np.nan) | {"id": i, "failed": 0, "error": ""}
        row |= {f: float(data.conditions[f][i]) for f in (*CONDITION_FIELDS, "nose_distance_mm")}
        views = {"": scene.views} | ({"v3_": scene.views[:3]} if len(scene.views) == 5 else {})
        for prefix, photos in views.items():
            start = time.perf_counter()
            try:
                head = fit(photos)
            except (
                Exception
            ) as e:  # FitError is a refusal; anything else is still one failed head, not a dead run
                if prefix == "":
                    row |= {"failed": 1, "error": f"{type(e).__name__}: {e}"}
                continue
            seconds = time.perf_counter() - start
            head = head if isinstance(head, Head) else Head(head)
            errors = head_errors(head.vertices, truth, world)
            if prefix == "":
                known = head_errors(head.vertices / head.scale * row["size"], truth, world)  # the right size
                row |= errors | {"seconds": seconds, "scale": head.scale}
                row |= {
                    "size_error_pct": abs(head.scale / row["size"] - 1) * 100,
                    "face_size_known": known["face"],
                    "nose_size_known": known["nose"],
                }
            else:
                row |= {prefix + m: errors[m] for m in RIGID}
        rows.append(row)
        if progress and (i + 1) % 500 == 0:
            progress(i + 1)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        for row in rows:
            out.writerow({k: "" if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()})


def _device(name: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def report_path(csv_path: Path) -> Path:
    """Where the report text goes: next to the CSV, named after it, so two runs never share a file."""
    return csv_path.with_suffix(".md")


def run_command(world: World, args: argparse.Namespace) -> None:
    from noseme_ml.eval.fitters import make_fit, release
    from noseme_ml.eval.report import read_errors, report

    data = load(args.path)
    name, fit = make_fit(args.fitter, world, _device(args.device))
    csv_path = args.csv or Path("outputs/synth") / args.path.name / "errors.csv"
    try:
        rows = run(world, data, fit, args.limit, lambda done: print(f"{done} heads", file=sys.stderr))
    finally:
        release()  # give the GPU back
    write_csv(rows, csv_path)
    m = data.manifest
    text = f"Fitter: {name}. Set: {args.path} (seed {m['seed']}, code {m['code_version']}).\n\n"
    text += report(read_errors(csv_path), rank_by=args.rank_by)
    report_path(csv_path).write_text(text + "\n")
    print(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="generate a set and write it")
    mk.add_argument("--heads", type=int, default=5000)
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--force", action="store_true", help="replace a set that is already there")
    rn = sub.add_parser("run", help="fit every head of a set and report the accuracy")
    rn.add_argument("--set", type=Path, required=True, dest="path")
    rn.add_argument(
        "--csv", type=Path, default=None, help="per-head errors (default outputs/synth/<set>/errors.csv)"
    )
    rn.add_argument("--fitter", default="auto", help="auto, fitter or mean (the mean head: no photos at all)")
    rn.add_argument("--limit", type=int, default=None, help="only the first N heads")
    rn.add_argument("--rank-by", default="nose", help="measure that orders the 20 worst heads")
    for p in (mk, rn):
        p.add_argument("--device", default="auto", help="auto, cpu or cuda")
        p.add_argument("--assets", default=None, help="FLAME folder (default NOSEME_ASSETS)")
        p.add_argument("--nice", type=int, default=10, help="CPU priority increment, so others keep working")
    args = ap.parse_args(argv)
    os.nice(args.nice)
    from noseme_ml.eval.harness import load_world

    world = load_world(_device(args.device), args.assets)
    if args.command == "run":
        return run_command(world, args)
    start = time.perf_counter()
    data = generate(world, args.heads, args.seed, lambda done: print(f"{done} heads", file=sys.stderr))
    save(data, args.out, args.force)
    size_mb = sum((args.out / f).stat().st_size for f in FILES) / 1e6
    seconds = time.perf_counter() - start
    print(f"{args.heads} heads, seed {args.seed}: {args.out} ({size_mb:.0f} MB, {seconds:.0f} s)")


if __name__ == "__main__":
    main()
