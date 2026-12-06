"""MICA and VGGT (#438) against our fit and the mean head, on the ``docs/EVAL.md`` rendered heads (seed 0).

The heads of ``learn.render.mediapipe_scenes``: FLAME 2023 identities, procedural skin, the real MediaPipe on
the renders, views front, right45 and left45. MICA sees the front render only, VGGT all three. Each method
gives a raw head (its own size), a ``_pipe`` head (our fit on it: cameras, expression, iris scale), as the
product would deliver it, and a ``_rigid`` head (the same with the expression held at zero).
Synthetic heads only, no photo of a person.

Usage: eval_shapes.py N_HEADS [methods, default mica,vggt] [--save OUT.npz] [--source depth|point]
  A method name ending in _pm uses VGGT's point map instead of its depth and cameras.
"""

import sys
import time
from collections import defaultdict

import numpy as np
import torch
from common import RIGID, fit_given, given_fitter, size_ratio, without_iris_scale

from noseme_ml.doctor import assets_dir
from noseme_ml.eval.harness import BASE_VIEWS, DISTANCE_MM, FOCAL_35MM, VIEW_AZIMUTH, load_world, score
from noseme_ml.eval.metrics import vertex_error
from noseme_ml.fit import Fitter
from noseme_ml.fit.observation import FitError, ViewObservation
from noseme_ml.fit.synthetic import render_scene
from noseme_ml.flame import load_masks
from noseme_ml.landmarks.detector import LandmarkDetector
from noseme_ml.learn.render import SIZE, draw, skin


def report(rows: dict, world) -> None:
    truth, face = np.stack(rows.pop("truth")), world.regions["face"]

    def fmt(stat):
        return f"{stat.mean:.2f}/{stat.median:.2f}/{stat.p95:.2f}"

    print(f"heads {len(truth)}  (mean/median/p95 mm, rigid on the face; size error %)")
    for name, heads in rows.items():
        pred = np.stack(heads)
        r = score(pred, truth, world)["rigid"]
        ratio = np.array([size_ratio(p, t, face) for p, t in zip(pred, truth, strict=True)])
        known = np.stack(
            [(p - p[face].mean(0)) / k + p[face].mean(0) for p, k in zip(pred, ratio, strict=True)]
        )
        pct = np.abs(ratio - 1) * 100
        print(
            f"{name:15s} face {fmt(r['face'])}  nose {fmt(r['nose'])}  tip_proj {fmt(r['tip_projection'])}  "
            f"pronasale {fmt(r['pronasale'])}  | size % {pct.mean():.1f}/{np.median(pct):.1f}  | size known: "
            f"face {fmt(vertex_error(known, truth, face, 'rigid', face))} "
            f"nose {fmt(vertex_error(known, truth, world.regions['nose'], 'rigid', face))}"
        )


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    source = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else "depth"
    n = int(args[0])
    methods = args[1].split(",") if len(args) > 1 else ["mica", "vggt"]
    dev = "cuda"
    world, ours = load_world(dev), Fitter.load(dev, learned=False)
    masks, detector = load_masks(assets_dir() / "flame" / "FLAME_masks.pkl"), LandmarkDetector()
    given = given_fitter(world.model.flame.template.cpu().numpy(), dev)
    rigid = given_fitter(world.model.flame.template.cpu().numpy(), dev, RIGID)
    mica = vggt = None
    if "mica" in methods:
        import mica as mica_module

        mica = mica_module.Mica(dev)
    if any(m.startswith("vggt") for m in methods):
        import vggt_shape

        vggt = vggt_shape.Vggt(dev)
    faces = world.model.flame.faces
    rows, secs, skipped = defaultdict(list), defaultdict(list), 0
    for i in range(n):
        camera = {"azimuths": tuple(VIEW_AZIMUTH[v] for v in BASE_VIEWS), "distance": DISTANCE_MM}
        truth = render_scene(world.model, world.eyeballs, np.random.default_rng([0, i]), **camera)
        look = np.random.default_rng([0, i, 7])
        albedo, photos, images, marks = skin(truth.vertices, masks, look), [], [], []
        for rot, trans in zip(truth.rotation, truth.translation, strict=True):
            image = draw(truth.vertices, faces, albedo, rot, trans, look)
            found = detector.detect(image, max_side=1024)
            if found.found:
                photos.append(ViewObservation(found.landmarks, SIZE, FOCAL_35MM))
                images.append(image)
                marks.append(found.landmarks)
        if len(photos) != len(BASE_VIEWS):
            skipped += 1
            continue
        heads = {}
        try:
            t = time.perf_counter()
            heads["ours"] = ours.fit(photos).vertices_mm
            secs["ours"].append(time.perf_counter() - t)
            heads["mean"] = world.mean_head
            if mica is not None:
                t = time.perf_counter()
                _, v2020 = mica.head(images[0], marks[0])
                secs["mica"].append(time.perf_counter() - t)
                heads["mica"] = world.to_frame(v2020)
                heads["mica_pipe"] = fit_given(given, photos, v2020).vertices_mm
                fixed = fit_given(rigid, photos, v2020)
                heads["mica_rigid"] = fixed.vertices_mm
                heads["mica_fixed"] = without_iris_scale(fixed).vertices_mm
            if vggt is not None:
                t = time.perf_counter()
                pred, crop_marks = vggt_shape.observe(vggt, images, marks)
                secs["vggt_net"].append(time.perf_counter() - t)
                for name in [m for m in methods if m.startswith("vggt")]:
                    t = time.perf_counter()
                    head = vggt_shape.head(
                        world.model, pred, crop_marks, "point" if name.endswith("_pm") else source
                    )
                    secs[name].append(time.perf_counter() - t)
                    heads[name] = world.to_frame(head)
                    heads[name + "_pipe"] = fit_given(given, photos, head).vertices_mm
                    fixed = fit_given(rigid, photos, head)
                    heads[name + "_rigid"] = fixed.vertices_mm
                    heads[name + "_fixed"] = without_iris_scale(fixed).vertices_mm
        except (FitError, RuntimeError, ValueError) as error:
            print(i, "skipped:", repr(error))
            skipped += 1
            continue
        rows["truth"].append(world.to_frame(truth.vertices))
        for k, v in heads.items():
            rows[k].append(v)
        if i % 10 == 9:
            print(f"{i + 1} heads done", flush=True)
    print(
        f"skipped {skipped}; seconds per head (median): "
        + ", ".join(f"{k} {np.median(v):.2f}" for k, v in secs.items())
    )
    if save:
        np.savez_compressed(save, **{k: np.stack(v) for k, v in rows.items()})
    report(dict(rows), world)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
