"""DK's MICA and VGGT heads for the NoW harness of #438 (``now_run.py``): all variants, one call a subject.

In ``now_run.py`` (with this folder on ``sys.path``)::

    import now_methods
    trials = now_methods.Trials(dev)  # once, before the subject loop
    ...
    heads.update(trials.heads(job, smirk=sh.smirk_vertices_mm(flame2020, beta)))  # after build("mean", ...)
    res["dk"] = trials.notes  # optional: seconds and the VGGT-camera reprojection error

Every head is (5023, 3) mm in FLAME topology, so ``now_metric.scan_error`` scores it like the others. The
variants (``methods`` picks a subset; MICA needs FLAME 2020 in ``assets/flame/FLAME2020/``):

- ``mica_raw``: MICA's FLAME 2020 head from the front photo, MICA's own metric size.
- ``mica`` / ``mica_fixed``: that head frozen in our landmark fit, with the iris scale / with it taken out.
- ``vggt_pure``: FLAME 2023 (300 shape, 20 expression) fitted to VGGT's depth points of all photos, no
  landmark fit. VGGT has no metric scale, so the size comes from the shape prior. ``vggt_pure_pm``: the
  same on VGGT's point map.
- ``vggt`` / ``vggt_fixed``: the ``vggt_pure`` head frozen in our landmark fit, iris scale / none.
- ``mica_vggt``, ``smirk_vggt``: VGGT's points fit offsets around MICA's or SMIRK's head (aligned to the
  FLAME 2023 frame) instead of around the mean head; ``_p10`` pulls ten times harder to that head.

Nothing here reads or writes a file; the photos stay in ``job``.
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from common import FROZEN, RIGID, fit_given, flame2023, given_fitter, kabsch, without_iris_scale

from noseme_ml.fit import Fitter

ALL = ("mica_raw", "mica", "mica_fixed", "vggt_pure", "vggt_pure_pm", "vggt", "vggt_fixed", "mica_vggt",
       "mica_vggt_p10", "smirk_vggt", "smirk_vggt_p10")  # fmt: skip


class Trials:
    def __init__(self, device: str = "cuda", methods: tuple[str, ...] = ALL):
        self.device, self.methods = device, set(methods)
        self.mica = self.vggt = None
        if any(m.startswith("mica") for m in self.methods):
            import mica

            self.mica = mica.Mica(device)
        if any("vggt" in m for m in self.methods):
            import vggt_shape

            self.vggt = vggt_shape.Vggt(device)
        self.model = Fitter.load(device, learned=False).model  # FLAME 2023 with the mean template
        self.notes: dict = {}

    @lru_cache(maxsize=2)  # noqa: B019 (one Trials per run)
    def _given(self, config_name: str):
        config = FROZEN if config_name == "frozen" else RIGID
        return given_fitter(flame2023().v_template * 1000.0, self.device, config)

    def _frozen(self, name: str, head: np.ndarray, observations, out: dict):
        """``name`` (iris scale) and ``name_fixed`` (none): ``head`` frozen inside our landmark fit."""
        result = None
        if name in self.methods:
            result = fit_given(self._given("frozen"), observations, head)
            out[name] = np.asarray(result.vertices_mm)
        if name + "_fixed" in self.methods:
            fixed = without_iris_scale(fit_given(self._given("rigid"), observations, head))
            out[name + "_fixed"] = np.asarray(fixed.vertices_mm)
        return result

    def heads(self, job, smirk: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """One subject's heads; ``job`` after ``run._landmarks``; ``smirk``: SMIRK's FLAME 2020 head, mm."""
        out, notes = {}, {}
        observations, views = job.observations, job.views
        marks = [o.landmarks_px for o in observations]
        mica_head = None
        if self.mica is not None:
            t = time.perf_counter()
            front = views.index("front")
            mica_head = self.mica.head(job.images["front"], marks[front])[1]
            notes["mica_s"] = time.perf_counter() - t
            if "mica_raw" in self.methods:
                out["mica_raw"] = mica_head
            self._frozen("mica", mica_head, observations, out)
        if self.vggt is not None:
            import vggt_cameras
            import vggt_shape

            t = time.perf_counter()
            order = sorted(range(len(views)), key=lambda k: views[k] != "front")  # front first: VGGT's frame
            pred, crop_marks = vggt_shape.observe(
                self.vggt, [job.images[views[k]] for k in order], [marks[k] for k in order]
            )
            notes["vggt_net_s"] = time.perf_counter() - t
            t = time.perf_counter()
            pure = vggt_shape.fit(self.model, pred, crop_marks)
            notes["vggt_fit_s"] = time.perf_counter() - t
            out["vggt_pure"] = pure.neutral
            own = vggt_cameras.own_fit(self.model, pure, pred, [observations[k] for k in order])
            notes["vggt_own_rmse_px"] = {
                views[k]: round(c.rmse_px, 2) for k, c in zip(order, own.cameras, strict=True)
            }
            if "vggt_pure_pm" in self.methods:
                out["vggt_pure_pm"] = vggt_shape.head(self.model, pred, crop_marks, "point")
            fitted = self._frozen("vggt", pure.neutral, observations, out)
            if fitted is not None:
                notes["vggt_ours_rmse_px"] = {
                    v: round(float(e), 2) for v, e in zip(views, fitted.rmse_px, strict=True)
                }
            template = flame2023().v_template * 1000.0
            for name, center in (("mica_vggt", mica_head), ("smirk_vggt", smirk)):
                if center is None:
                    continue
                placed = kabsch(np.asarray(center, dtype=float), template)
                for suffix, prior in (("", 1.0), ("_p10", 10.0)):
                    if name + suffix in self.methods:
                        out[name + suffix] = vggt_shape.head(
                            self.model, pred, crop_marks, center=placed, shape_prior=prior
                        )
            torch.cuda.empty_cache()
        self.notes = notes
        return {k: v for k, v in out.items() if k in self.methods}
