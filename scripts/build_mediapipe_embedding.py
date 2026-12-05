#!/usr/bin/env python3
"""Rebuild assets/flame/mediapipe_dense_embedding.npz: all 468 MediaPipe face points on the FLAME surface.

    uv run python scripts/build_mediapipe_embedding.py [--template auto|pkl|obj] [--assets DIR]

Needs (run scripts/fetch_assets.sh first): mediapipe/canonical_face_model.obj, flame/FLAME_masks.pkl and
flame/mediapipe_landmark_embedding.npz (the 105-point seed). The template is the mean head of
flame/flame2023_Open.pkl when it exists, else flame/head_template.obj. Only the triangle topology is stored,
so the two give nearly the same file. Prints the numbers that say whether the result can be trusted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding import Embedding, build_dense_embedding, cross_validate, surface_triangles
from noseme_ml.flame import load_flame, load_masks, read_obj

CANONICAL_COMMIT = "a908d668c730da128dfa8d9f6bd25d519d006692"  # google-ai-edge/mediapipe, see fetch_assets.sh
# MediaPipe's FACEMESH_NOSE vertices, to count how many land on the FLAME nose mask.
MP_NOSE = sorted({
    193, 168, 417, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115,
    48, 64,
})  # fmt: skip


def stats(mm: np.ndarray) -> str:
    return f"mean {mm.mean():.2f}  p90 {np.percentile(mm, 90):.2f}  max {mm.max():.2f} mm"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", type=Path, default=assets_dir())
    ap.add_argument("--template", choices=("auto", "pkl", "obj"), default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    flame_dir = args.assets / "flame"
    out = args.out or flame_dir / "mediapipe_dense_embedding.npz"

    pkl = flame_dir / "flame2023_Open.pkl"
    use_pkl = args.template == "pkl" or (args.template == "auto" and pkl.exists())
    if use_pkl:
        model = load_flame(pkl)
        vertices, faces, source = model.v_template, model.faces, "flame2023_Open.pkl mean head"
    else:
        model = None
        vertices, faces = read_obj(flame_dir / "head_template.obj")
        source = "head_template.obj (SMIRK, FLAME 2020 mean head with new UVs)"
    # The SMIRK template sits 1.5 m up; only the shape matters here, so center it.
    vertices = vertices - vertices.mean(0)
    canonical, _ = read_obj(args.assets / "mediapipe" / "canonical_face_model.obj")
    masks = load_masks(flame_dir / "FLAME_masks.pkl")
    seed = Embedding.load(flame_dir / "mediapipe_landmark_embedding.npz")
    triangles = surface_triangles(faces, masks)

    dense, dist = build_dense_embedding(canonical, vertices, faces, seed, triangles)
    cv = cross_validate(canonical, vertices, faces, seed, triangles)

    print(f"template: {source}, {len(vertices)} vertices; canonical model: {len(canonical)} points")
    print(f"face triangles used: {len(triangles)} of {len(faces)}")
    print(f"warped point to surface distance (all {len(canonical)}): {stats(dist * 1000)}")
    print(f"5-fold held-out error of the warp on the {len(seed.landmark_indices)} seed points: {stats(cv)}")

    def seed_gap_mm(v: np.ndarray) -> np.ndarray:
        ours = dense.points(v, faces)[seed.landmark_indices]
        return np.linalg.norm(ours - seed.points(v, faces), axis=1) * 1000

    print(f"105 seed points, ours vs given, on the template: {stats(seed_gap_mm(vertices))}")
    if model is not None:
        rng = np.random.default_rng(0)
        heads = [vertices + model.shapedirs[:, :, :100] @ rng.standard_normal(100) for _ in range(50)]
        gaps = np.concatenate([seed_gap_mm(v) for v in heads])
        print(f"same, on 50 random heads (100 shape PCs, N(0,1)): {stats(gaps)}")
    on_nose = np.zeros(len(vertices), dtype=bool)
    on_nose[masks["nose"]] = True
    corner = faces[dense.face_idx][np.arange(len(canonical)), dense.bary.argmax(1)]
    hit = on_nose[corner[MP_NOSE]]
    print(f"MediaPipe nose points on the FLAME nose mask (nearest vertex): {hit.sum()} of {len(MP_NOSE)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    dense.save(
        out,
        source=f"canonical_face_model.obj at mediapipe {CANONICAL_COMMIT}, registered to {source}",
        method="similarity and thin-plate spline on the 105 seed points, closest point on the FLAME face",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
