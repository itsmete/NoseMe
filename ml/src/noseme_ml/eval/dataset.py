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
    World,
)
from noseme_ml.eval.metrics import aligned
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
    cond = {f: [] for f in (*Condition.__dataclass_fields__, "nose_distance_mm")}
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
        for f in Condition.__dataclass_fields__:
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


def _device(name: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="generate a set and write it")
    mk.add_argument("--heads", type=int, default=5000)
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--device", default="auto", help="auto, cpu or cuda")
    mk.add_argument(
        "--assets", default=None, help="folder of FLAME and the embedding (default NOSEME_ASSETS)"
    )
    mk.add_argument(
        "--nice", type=int, default=10, help="CPU priority increment: low, so others keep working"
    )
    mk.add_argument("--force", action="store_true", help="replace a set that is already there")
    args = ap.parse_args(argv)
    os.nice(args.nice)
    from noseme_ml.eval.harness import load_world

    world = load_world(_device(args.device), args.assets)
    start = time.perf_counter()
    data = generate(world, args.heads, args.seed, lambda done: print(f"{done} heads", file=sys.stderr))
    save(data, args.out, args.force)
    size_mb = sum((args.out / f).stat().st_size for f in FILES) / 1e6
    seconds = time.perf_counter() - start
    print(f"{args.heads} heads, seed {args.seed}: {args.out} ({size_mb:.0f} MB, {seconds:.0f} s)")


if __name__ == "__main__":
    main()
