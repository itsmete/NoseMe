"""Score a fit against a known head, in millimeters, with the shared metrics of ``noseme_ml.eval``.

Every head, true or fitted, is moved into its own contract head frame (origin at the tragion midpoint,
Frankfurt plane level) before the vertices are compared, as the product delivers it. The baseline is the
FLAME mean head in its own frame: what you get with no photos at all.

What is reported, pooled over vertices and heads (mean, median, 95th percentile):
- face and nose vertex error after a rigid alignment (no scale) fitted on the ``face`` region, because the
  back of the head is not seen in any photo, and the same errors in the head frame with no alignment at all;
- the nose points of ``docs/ML_INTERFACE.md`` section 6, with the vertices of the shared table
  (``noseme_ml.export.vertices.LANDMARKS``): the pronasale error (distance between the fitted and the true
  pronasale vertex), the tip projection error and the alar base width error, after the same alignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from noseme_ml.eval import NoseLandmarks, Stat, nose_errors, vertex_error
from noseme_ml.fit.frame import DEFAULT_ANCHORS, Anchors, head_frame
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.multiview import FitConfig, fit_views
from noseme_ml.fit.result import finish
from noseme_ml.fit.synthetic import render_scene


def head_in_frame(
    model: LandmarkFlame, ids: np.ndarray, shape, expression, anchors: Anchors = DEFAULT_ANCHORS
):
    """Vertices (V, 3) of a FLAME head in the contract frame, with no scale applied."""
    verts = model.vertices(shape, expression).cpu().numpy()
    pts = model.surface_points(shape, expression).cpu().numpy()
    row = {int(m): i for i, m in enumerate(ids)}
    rot, origin = head_frame(verts, pts[row[anchors.lid_left]], pts[row[anchors.lid_right]], anchors)
    return (verts - origin) @ rot.T


def score(
    pred: np.ndarray, truth: np.ndarray, masks: dict[str, np.ndarray], nose: NoseLandmarks, align: str
) -> dict[str, Stat]:
    """Vertex errors of the face and nose regions and the nose point errors of ``(N, V, 3)`` heads.

    Any alignment is fitted on the face region.
    """
    face = masks["face"]
    return {
        "face": vertex_error(pred, truth, face, align, face),
        "nose": vertex_error(pred, truth, masks["nose"], align, face),
        **nose_errors(pred, truth, nose, align, face),
    }


@dataclass
class Benchmark:
    fit: dict[str, dict[str, Stat]]  # by alignment ("rigid", "none"), then by name
    mean_head: dict[str, dict[str, Stat]]
    seconds: np.ndarray
    rmse_px: np.ndarray

    def table(self) -> str:
        lines = []
        titles = {"rigid": "rigid alignment on the face region", "none": "in the head frame, no alignment"}
        for align, title in titles.items():
            lines.append(f"error in mm, {title} (mean / median / p95)      fit              mean head")
            for key in self.fit[align]:
                fit, mean = self.fit[align][key], self.mean_head[align][key]
                lines.append(
                    f"  {key:<16}{fit.mean:>6.2f} /{fit.median:>5.2f} /{fit.p95:>5.2f}"
                    f"      {mean.mean:>6.2f} /{mean.median:>5.2f} /{mean.p95:>5.2f}"
                )
        fit_time = f"{self.seconds.mean():.2f} s (max {self.seconds.max():.2f})"
        lines.append(f"fit time {fit_time}, landmark rmse {self.rmse_px.mean():.2f} px")
        return "\n".join(lines)


def benchmark(
    model: LandmarkFlame,
    ids: np.ndarray,
    masks: dict[str, np.ndarray],
    n_heads: int = 10,
    seed: int = 0,
    config: FitConfig | None = None,
    **scene: object,
) -> Benchmark:
    """Random FLAME identities, photographed by synthetic cameras, fitted, scored against truth and mean head.

    ``scene`` goes to ``render_scene`` (``azimuths``, ``noise_px``, ``n_shape``, ``size`` and so on).
    """
    eyeballs = {"left": masks["left_eyeball"], "right": masks["right_eyeball"]}
    zero_s = torch.zeros(model.shape_basis.shape[0], dtype=model.dtype, device=model.mean.device)
    zero_e = torch.zeros(model.expr_basis.shape[0], dtype=model.dtype, device=model.mean.device)
    mean_head = head_in_frame(model, ids, zero_s, zero_e)
    nose = NoseLandmarks.from_table()
    size = float(scene.get("size", 1.0))
    # One throw-away fit first, so CUDA start-up is not counted in the timings.
    warm = render_scene(model, eyeballs, np.random.default_rng([seed, 999]), **scene)
    fit_views(warm.views, model, ids, config)
    fits, truths, seconds, rmse = [], [], [], []
    for i in range(n_heads):
        scene_i = render_scene(model, eyeballs, np.random.default_rng(seed + i), **scene)
        result = finish(fit_views(scene_i.views, model, ids, config), scene_i.views, model, ids, eyeballs)
        fits.append(result.vertices_mm)
        truths.append(head_in_frame(model, ids, scene_i.shape, scene_i.expression) * size)
        seconds.append(result.timings["total"])
        rmse.append(result.rmse_px.mean())
    fits, truths = np.stack(fits), np.stack(truths)
    means = np.broadcast_to(mean_head, truths.shape)
    both = ("rigid", "none")
    return Benchmark(
        {a: score(fits, truths, masks, nose, a) for a in both},
        {a: score(means, truths, masks, nose, a) for a in both},
        np.array(seconds),
        np.array(rmse),
    )


def main(argv: list[str] | None = None) -> None:
    """``uv run python -m noseme_ml.fit.evaluate``: the benchmark on the real FLAME 2023 head."""
    import argparse

    from noseme_ml.doctor import assets_dir
    from noseme_ml.fit.fitter import Fitter
    from noseme_ml.flame import load_masks

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--noise", type=float, default=1.5, help="landmark noise in pixels per axis")
    ap.add_argument("--views", type=int, default=5, choices=(3, 5), help="3: front and 45s; 5: and profiles")
    ap.add_argument("--n-shape", type=int, default=300, help="how many shape PCs the true heads use")
    ap.add_argument("--bias", type=float, default=0.0, help="fixed landmark offset in mm, same in every view")
    ap.add_argument("--size", type=float, default=1.0, help="true head size relative to the FLAME head")
    args = ap.parse_args(argv)

    fitter = Fitter.load()
    masks = load_masks(assets_dir() / "flame" / "FLAME_masks.pkl")
    azimuths = (0.0, -45.0, 45.0, -90.0, 90.0)[: args.views]
    result = benchmark(
        fitter.model, fitter.landmark_ids, masks, args.heads,
        noise_px=args.noise, n_shape=args.n_shape, size=args.size, azimuths=azimuths, bias_mm=args.bias,
    )  # fmt: skip
    print(f"{args.heads} heads, {args.views} views, {args.noise} px noise, {args.n_shape} true PCs")
    print(result.table())


if __name__ == "__main__":
    main()
