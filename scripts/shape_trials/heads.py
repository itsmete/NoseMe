"""Heads (GLB and the rest of the output folder) whose face shape comes from MICA or VGGT, the rest from us.

Usage: heads.py mica|vggt OUT_ROOT pure|nose pipe|rigid|fixed|own p01=<folder> ...
  Each folder holds front.jpg, right45.jpg, left45.jpg (right90 and left90 are used when present).
  pure: no nose stage; nose: our nose and eyelid stage on top. pipe: our fit fits cameras, expression and
  the iris scale on the given head; rigid: cameras and the iris scale only (expression held at zero);
  fixed: as rigid, then the iris scale taken out, so the head keeps the size the shape source gave it.
  own (VGGT only): no landmark fit at all; the texture is baked through VGGT's own cameras.
Photos and heads stay on this machine (``outputs/`` is gitignored): they are personal data.
"""

import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from common import FROZEN, RIGID, fit_given, given_fitter, without_iris_scale

import noseme_ml
from noseme_ml import CaptureSet
from noseme_ml.pipeline import run
from noseme_ml.pipeline.report import write_report

VIEWS = ("front", "right45", "left45", "right90", "left90")


def drain(gen):
    if gen is None:
        return None
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


@lru_cache(maxsize=1)
def flame_model():
    from noseme_ml.fit import Fitter

    return Fitter.load("cuda").model


def vggt_scan(source, job):
    """VGGT on every photo (front first: its frame) and FLAME fitted to its points; and that order."""
    import vggt_shape

    marks = [o.landmarks_px for o in job.observations]
    order = sorted(range(len(job.views)), key=lambda k: job.views[k] != "front")
    pred, crop_marks = vggt_shape.observe(
        source, [job.images[job.views[k]] for k in order], [marks[k] for k in order]
    )
    return vggt_shape.fit(flame_model(), pred, crop_marks), pred, order


def shape_head(method, source, job) -> np.ndarray:
    """The neutral head (5023, 3) mm from MICA (front photo) or VGGT (every photo with a face)."""
    if method == "mica":
        front = job.views.index("front")
        return source.head(job.images["front"], job.observations[front].landmarks_px)[1]
    return vggt_scan(source, job)[0].neutral


def own_cameras(source, job):
    """VGGT's head and VGGT's own cameras as our ``FitResult``, cameras in ``job.views`` order."""
    import vggt_cameras

    scan_fit, pred, order = vggt_scan(source, job)
    result = vggt_cameras.own_fit(flame_model(), scan_fit, pred, [job.observations[k] for k in order])
    return replace(result, cameras=[result.cameras[k] for k in np.argsort(order)])


def main():
    method, out_root, variant, mode = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    assert method in ("mica", "vggt") and variant in ("pure", "nose")
    assert mode in ("pipe", "rigid", "fixed") or (mode == "own" and method == "vggt")
    device = "cuda"
    noseme_ml.warmup()
    if method == "mica":
        import mica

        source = mica.Mica(device)
    else:
        import vggt_shape

        source = vggt_shape.Vggt(device)
    fitter = None
    for arg in sys.argv[5:]:
        name, folder = arg.split("=", 1)
        fitter = build(name, Path(folder), out_root, method, source, fitter, variant, mode, device)
        torch.cuda.empty_cache()


def build(name, folder, out_root, method, source, fitter, variant, mode, device):
    """One person's output folder; returns the given-shape fitter, made on the first head and reused."""
    slots = {v: folder / f"{v}.jpg" for v in VIEWS if (folder / f"{v}.jpg").is_file()}
    job = run.Job(CaptureSet(**slots), out_root / name)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    ms, start = {}, time.perf_counter()

    def stage(label, call):
        t = time.perf_counter()
        result = call()
        ms[label] = (time.perf_counter() - t) * 1000
        return result

    stage("qc", lambda: run._qc(job))
    stage("landmarks", lambda: drain(run._landmarks(job)))
    if mode == "own":
        job.fit = stage("fit", lambda: own_cameras(source, job))  # VGGT and its FLAME fit together
    else:
        head = stage("shape", lambda: shape_head(method, source, job))
        if fitter is None:
            fitter = given_fitter(head, device, FROZEN if mode == "pipe" else RIGID)
        job.fit = stage("fit", lambda: fit_given(fitter, job.observations, head))
    if mode == "fixed":
        job.fit = without_iris_scale(job.fit)
    if variant == "nose":
        stage("nose", lambda: drain(run._nose(job)))
    stage("texture", lambda: drain(run._texture(job)))
    stage("tools", lambda: run._tools(job))
    stage("export", lambda: drain(run._export(job)))
    job.ms = {"nose": 0.0, **{k: v for k, v in ms.items() if k != "shape"}}
    try:
        write_report(job)
    except Exception as error:  # the report is not needed for the viewer
        print(name, "report skipped:", repr(error))
    print(
        name, method, variant, mode, sorted(slots), f"{time.perf_counter() - start:.2f} s",
        {k: round(v) for k, v in ms.items()}, f"scale {job.fit.scale:.3f}",
        f"rmse_px {np.round(job.fit.rmse_px, 1).tolist()}",
    )  # fmt: skip
    return fitter


if __name__ == "__main__":
    main()
