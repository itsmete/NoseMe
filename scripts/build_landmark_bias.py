"""Calibrate the fit on rendered heads: writes assets/learned/landmark_bias.npz (gitignored).

    python scripts/build_landmark_bias.py --skins outputs/real_tex/p0?/texture.png

Random FLAME heads (scene seed 201, not the EVAL.md test heads of seed 0) are drawn with each skin in turn
and the real MediaPipe finds their landmarks (``noseme_ml.learn.render``). Two things are measured on them
(``noseme_ml.learn.bias``): where MediaPipe reads each landmark next to its embedded surface point, and how
the fitted shape relates to the true one. ``--skins`` are baked ``texture.png`` files in FLAME's UV layout:
photo-like skins carry over to real photos, the plain skin of the renderer (no ``--skins``) does so less well.
The file holds no pixel of any skin. Needs the GPU, about 3 minutes.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from noseme_ml.doctor import assets_dir
from noseme_ml.eval.harness import load_world
from noseme_ml.fit import Fitter
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.observation import FitError
from noseme_ml.flame import load_masks
from noseme_ml.landmarks.detector import LandmarkDetector
from noseme_ml.learn.bias import FILE, learn_shape_map, measure_bias
from noseme_ml.learn.render import load_skin, mediapipe_scenes


def calibrate(fitter: Fitter, scenes: list, n_true: int = 100, log=print) -> dict[str, np.ndarray]:
    """The arrays of the file, from scenes with MediaPipe landmarks. ``fitter`` must be without a bias."""
    ids, plain = fitter.landmark_ids, fitter.model
    offset, before, after = measure_bias(plain, ids, scenes)
    log(f"MediaPipe against the embedding, RMS in the image: {before.mean():.2f} mm, {after.mean():.2f} with")
    log(f"the offsets (mean length {np.linalg.norm(offset, axis=1).mean():.2f} mm)")
    moved = replace(fitter, model=LandmarkFlame(plain.flame, plain.layer, offset=offset))
    fitted, true = [], []
    for scene in scenes:
        try:
            fitted.append(moved.fit(scene.views).shape)
        except FitError:
            continue
        true.append(scene.shape.cpu().numpy()[:n_true])
    shape_map = learn_shape_map(np.stack(fitted), np.stack(true))
    return {"landmark_ids": ids, "offset": offset, "shape_map": shape_map, "rms_mm": after}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skins", type=Path, nargs="*", default=[], help="baked texture.png files")
    ap.add_argument("--heads", type=int, default=750)
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--out", type=Path, default=assets_dir() / FILE)
    args = ap.parse_args()
    world, fitter = load_world("cuda", bias=False), Fitter.load("cuda", learned=False, bias=False)
    masks = load_masks(assets_dir() / "flame" / "FLAME_masks.pkl")
    skins = [load_skin(path, "cuda") for path in args.skins]
    scenes = mediapipe_scenes(world, masks, LandmarkDetector(), args.heads, args.seed, skins=skins)
    print(f"{len(scenes)} of {args.heads} heads, {len(skins) or 'the plain'} skin(s)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    note = f"{len(scenes)} rendered heads of seed {args.seed}, {len(skins)} baked skins, real MediaPipe"
    np.savez(args.out, note=np.asarray(note), **calibrate(fitter, scenes))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
