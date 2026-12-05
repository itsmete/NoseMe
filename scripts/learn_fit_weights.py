"""Learn the fit settings on rendered synthetic heads (#74), or compare them with the hand-tuned ones.

    python scripts/learn_fit_weights.py train     # writes assets/learned/fit_weights.json (gitignored)
    python scripts/learn_fit_weights.py compare   # hand-tuned against learned, on unseen heads

The learned file comes from FLAME renders, so it stays in ``assets/`` (``NOSEME_ASSETS``), never in the repo.

Train, validation and test heads are different identities (scene seeds 201, 202 and 0, the EVAL.md heads).
Their landmarks come from the real MediaPipe run on renders (``noseme_ml.learn.render``). Needs the GPU.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.eval.harness import Head, evaluate, load_world, make_scenes
from noseme_ml.fit import FitConfig, Fitter
from noseme_ml.flame import load_masks
from noseme_ml.landmarks.detector import LandmarkDetector
from noseme_ml.learn import save_settings
from noseme_ml.learn.render import mediapipe_scenes
from noseme_ml.learn.train import search_scalars, train_trust

KEYS = ("face", "nose", "pronasale", "tip_projection")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("train", "compare"))
    ap.add_argument("--train", type=int, default=240, help="training heads")
    ap.add_argument("--val", type=int, default=60, help="validation heads (picks the epoch)")
    ap.add_argument("--heads", type=int, default=60, help="test heads for compare")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--k", type=int, default=3, help="Gauss-Newton steps unrolled")
    ap.add_argument("--nose-weight", type=float, default=1.0, help="extra weight of the nose in the loss")
    args = ap.parse_args()
    world, fitter = load_world("cuda"), Fitter.load("cuda", learned=False)
    masks, detector = load_masks(assets_dir() / "flame" / "FLAME_masks.pkl"), LandmarkDetector()

    def errors(cfg: FitConfig, trust, scenes, warmup=False):
        tuned = replace(fitter, config=cfg, landmark_weights=trust)

        def fit(views):
            result = tuned.fit(views)
            return Head(result.vertices_mm, result.scale)

        return evaluate(fit, scenes, world, warmup=warmup)

    def score(cfg, trust, scenes) -> float:
        rigid = errors(cfg, trust, scenes).errors["rigid"]
        return rigid["face"].mean + args.nose_weight * rigid["nose"].mean

    if args.step == "train":
        start, hand = time.perf_counter(), FitConfig()
        train = mediapipe_scenes(world, masks, detector, args.train, 201)
        val = mediapipe_scenes(world, masks, detector, args.val, 202)
        cfg = search_scalars(lambda c: score(c, None, train), hand)
        print(f"scalars: validation {score(hand, None, val):.4f} -> {score(cfg, None, val):.4f}")
        trust = train_trust(
            fitter.model,
            fitter.landmark_ids,
            train,
            cfg,
            lambda t: score(cfg, t, val),
            world.regions,
            epochs=args.epochs,
            k=args.k,
            nose_weight=args.nose_weight,
        )
        changed = {k: v for k, v in asdict(cfg).items() if v != getattr(hand, k)}
        note = f"#74: {len(train)} rendered heads, real MediaPipe, K={args.k}, best of {args.epochs} epochs"
        print(f"wrote {save_settings(changed, fitter.landmark_ids, trust, note)}")
        peak = torch.cuda.max_memory_allocated() / 2**20
        print(f"{changed}, trust 5/50/95%: {np.percentile(trust, [5, 50, 95]).round(2)}")
        print(f"train time {time.perf_counter() - start:.0f} s, GPU peak {peak:.0f} MiB")
        return
    learned = Fitter.load("cuda", learned=True)
    tests = {"rendered, MediaPipe": mediapipe_scenes(world, masks, detector, args.heads, 0),
             "pixel noise only (make_scenes)": make_scenes(world, args.heads, 0)}  # fmt: skip
    print("| test heads | settings | " + " | ".join(KEYS) + " | face, head frame | fit s |")
    for name, scenes in tests.items():
        for label, f in (("hand-tuned", fitter), ("learned", learned)):
            r = errors(f.config, f.landmark_weights, scenes, warmup=True)
            rigid, head_frame = r.errors["rigid"], r.errors["none"]["face"]
            cells = [rigid[k].mean for k in KEYS] + [head_frame.mean, r.seconds.mean]
            print(f"| {name} ({r.n_heads}) | {label} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")


if __name__ == "__main__":
    main()
