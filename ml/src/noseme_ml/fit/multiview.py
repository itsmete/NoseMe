"""Multi-view fit of FLAME shape, expression, a shared focal length and a pose per view to landmarks.

Pure torch, no renderer. The cost is a robust (Geman-McClure) reprojection error of the embedded landmarks,
each weighted by how squarely its surface faces the camera, plus Gaussian priors on shape, expression and
focal. It is minimized by Levenberg-Marquardt with the robust and visibility weights refreshed every
iteration (IRLS). The shape opens up in stages. All landmark maths is linear in the coefficients, so a step
is cheap. Output is in the FLAME frame; ``noseme_ml.fit.result`` moves it into the contract head frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from noseme_ml.fit.camera import focal_px, project, so3_exp
from noseme_ml.fit.init import azimuth_of, initial_pose
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.observation import FitError, ViewObservation
from noseme_ml.fit.weights import geman_mcclure_weight, static_weights, visibility


@dataclass(frozen=True)
class FitConfig:
    # Landmark noise as a fraction of the face size in the image (the median landmark distance from the
    # center, about 0.3 of the face width), so 0.03 is 3 to 6 px on a typical photo. It also sets how strongly
    # the priors pull and how far the robust loss reaches. Picked on synthetic scenes (a clean fit costs
    # 4 percent, a 1.5 mm landmark offset gains 25 percent against 0.01): tune with held-out real views.
    sigma_rel: float = 0.03
    # (active shape PCs, LM iterations) per stage; a pose-only stage with the mean head comes first.
    shape_schedule: tuple[tuple[int, int], ...] = ((30, 8), (100, 10), (300, 10))
    pose_iterations: int = 8
    robust_c: tuple[float, ...] = (10.0, 5.0, 3.0, 3.0)  # Geman-McClure scale in sigma, per stage
    n_expression: int = 20
    shape_prior: float = 1.0  # weight on 0.5 * coefficient^2 next to the landmark errors in sigma units
    expression_prior: float = 4.0
    focal_sigma: float = 0.1  # prior std of log(focal / initial focal) when every photo has an EXIF focal
    focal_sigma_unknown: float = 0.3  # the same when some photo has none and the phone default is a guess
    oval_weight: float = 0.3
    # Normal-ray cosine range of the visibility ramp: far-side points out, silhouette points in.
    visibility: tuple[float, float] = (-0.2, 0.3)
    # "analytic": the Jacobian written out, for the active parameters only. "autodiff": torch.func.jacfwd
    # over every parameter; slower, kept as the reference the tests compare against.
    jacobian: Literal["analytic", "autodiff"] = "analytic"

    def __post_init__(self):
        if self.jacobian not in ("analytic", "autodiff"):
            raise ValueError(f"jacobian is 'analytic' or 'autodiff', not {self.jacobian!r}")


@dataclass
class RawFit:
    shape: torch.Tensor  # (K,) coefficients, zero beyond the opened PCs
    expression: torch.Tensor  # (E,)
    focal_px: np.ndarray  # (V,)
    rotation: np.ndarray  # (V, 3, 3) FLAME frame to camera
    translation: np.ndarray  # (V, 3) mm
    rmse_px: np.ndarray  # (V,) over the visible, non-outline landmarks that are not switched off
    azimuth_deg: np.ndarray  # (V,) where each camera ended up around the head (camera.py convention)
    log_focal: float  # log(focal / starting focal), the same for every view
    cost: float
    timings: dict[str, float] = field(default_factory=dict)


def fit_views(
    views: list[ViewObservation],
    model: LandmarkFlame,
    landmark_ids: np.ndarray,
    config: FitConfig | None = None,
    landmark_weights: np.ndarray | torch.Tensor | None = None,
) -> RawFit:
    """Fit all views at once. ``landmark_ids`` are the MediaPipe indices of the model's landmark rows.

    ``landmark_weights`` (N,) multiplies the trust of each landmark row (default all 1), on top of the outline
    weight and the visibility. Together with ``FitConfig`` it holds every weight of the loss as a plain input.
    """
    cfg = config or FitConfig()
    dev, dt = model.mean.device, model.dtype
    n_view = len(views)
    n_shape, n_expr = model.shape_basis.shape[0], min(cfg.n_expression, model.expr_basis.shape[0])
    focal_sigma = cfg.focal_sigma if all(v.focal_35mm for v in views) else cfg.focal_sigma_unknown
    t0 = time.perf_counter()

    obs = torch.as_tensor(np.stack([v.landmarks_px[landmark_ids, :2] for v in views]), dtype=dt, device=dev)
    centers = torch.as_tensor(
        [[v.image_size[0] / 2, v.image_size[1] / 2] for v in views], dtype=dt, device=dev
    )
    focal0 = torch.as_tensor([focal_px(v.focal_35mm, *v.image_size) for v in views], dtype=dt, device=dev)
    face = (obs - obs.median(dim=1, keepdim=True).values).norm(dim=-1).median(dim=1).values
    sigma = (cfg.sigma_rel * face)[:, None]  # (V, 1) px
    outline_w = torch.as_tensor(static_weights(landmark_ids, cfg.oval_weight), dtype=dt, device=dev)
    trust = torch.ones_like(outline_w)
    if landmark_weights is not None:
        trust = torch.as_tensor(landmark_weights, dtype=dt, device=dev)
    static_w = outline_w * trust

    zeros_s, zeros_e = torch.zeros(n_shape, dtype=dt, device=dev), torch.zeros(n_expr, dtype=dt, device=dev)
    mean_pts, mean_nrm = model.points(zeros_s, zeros_e), model.normals(zeros_s, zeros_e)
    # Read back once for the pose search, which runs on the CPU, instead of once per view and number
    mean_pts, mean_nrm, obs_np, outline_np, focal0_np, centers_np = (
        a.cpu().numpy() for a in (mean_pts, mean_nrm, obs, outline_w, focal0, centers)
    )
    rot0, trans = [], []
    for i, v in enumerate(views):
        guess = initial_pose(
            mean_pts, mean_nrm, obs_np[i], outline_np,
            float(focal0_np[i]), float(centers_np[i, 0]), float(centers_np[i, 1]),
            v.azimuth_deg,
            v.azimuth_fallback_deg,
        )  # fmt: skip
        if guess is None:
            raise FitError(i, "no camera azimuth explains the landmarks")
        rot0.append(guess.rotation)
        trans.append(guess.translation)
    rot = torch.as_tensor(np.stack(rot0), dtype=dt, device=dev)
    t_init = time.perf_counter() - t0

    # Parameters: shape (K), expression (E), log focal factor (1), rotation update (3V), translation (3V).
    sizes = (n_shape, n_expr, 1, 3 * n_view, 3 * n_view)
    ofs = np.concatenate([[0], np.cumsum(sizes)])
    x = torch.zeros(int(ofs[-1]), dtype=dt, device=dev)
    x[ofs[4] : ofs[5]] = torch.as_tensor(np.stack(trans), dtype=dt, device=dev).reshape(-1)
    # A residual of sqrt(weight) * coefficient costs 0.5 * weight * coefficient^2.
    prior_w = torch.cat(
        [torch.full((n_shape,), cfg.shape_prior), torch.full((n_expr,), cfg.expression_prior)]
    )
    prior_w = prior_w.sqrt().to(dt).to(dev)
    eye_v = torch.eye(n_view, dtype=dt, device=dev)
    # On the GPU both halves of an LM try are CUDA graphs, captured on the first fit of a kind and replayed
    # after: a try costs a few launches instead of hundreds. A graph reads fixed addresses, so this fit's
    # inputs go into buffers kept with the graphs. One fit at a time per model, as everywhere in the pipeline.
    graphs = None
    if dev.type == "cuda" and cfg.jacobian == "analytic":
        kind = (n_view, focal_sigma, cfg)
        if kind not in model.fit_graphs and len(model.fit_graphs) >= 4:  # each kind holds ~50 MB of GPU
            model.fit_graphs.pop(next(iter(model.fit_graphs)))
        graphs = model.fit_graphs.setdefault(kind, {})
        fresh = (obs, centers, focal0, sigma, static_w, prior_w, eye_v)
        held = graphs.setdefault("inputs", [torch.empty_like(a) for a in fresh])
        obs, centers, focal0, sigma, static_w, prior_w, eye_v = (
            h.copy_(a) for h, a in zip(held, fresh, strict=True)
        )

    def split(vec: torch.Tensor):
        return (
            vec[ofs[0] : ofs[1]], vec[ofs[1] : ofs[2]], vec[ofs[2]], vec[ofs[3] : ofs[4]].reshape(-1, 3),
            vec[ofs[4] : ofs[5]].reshape(-1, 3),
        )  # fmt: skip

    def pixels(cam: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return project(cam, (focal0 * torch.exp(g))[:, None, None], centers[:, None])

    def look(vec: torch.Tensor, rot_base: torch.Tensor):
        """Landmarks turned to each camera, camera points, pixels and pixel errors in sigma, all at ``vec``.

        The rotation update in ``vec`` is taken as zero, which ``run_stage`` keeps true.
        """
        beta, psi, g, _, t = split(vec)
        q = torch.einsum("vij,nj->vni", rot_base, model.points(beta, psi))
        cam = q + t[:, None]
        px = pixels(cam, g)
        return q, cam, px, (px - obs) / sigma[..., None]

    def stacked(vec: torch.Tensor, err: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """The residual vector: weighted landmark errors, then the shape, expression and focal priors."""
        beta, psi, g, _, _ = split(vec)
        data = err * w.sqrt()[..., None]
        return torch.cat([data.reshape(-1), torch.cat([beta, psi]) * prior_w, (g / focal_sigma)[None]])

    def residual(vec, rot_base, w):
        """The residual as a function of every parameter, rotation update included: what jacfwd traces."""
        beta, psi, g, om, t = split(vec)
        cam = torch.einsum("vij,nj->vni", so3_exp(om) @ rot_base, model.points(beta, psi)) + t[:, None]
        return stacked(vec, (pixels(cam, g) - obs) / sigma[..., None], w)

    def weights(vec, rot_base, cam, err, c):
        """IRLS weights of every landmark in every view, and the visibility part of them."""
        beta, psi, _, _, _ = split(vec)
        n_cam = torch.einsum("vij,nj->vni", rot_base, model.normals(beta, psi))
        vis = visibility(cam, n_cam, *cfg.visibility)
        return static_w * vis * geman_mcclure_weight(err.norm(dim=-1), c), vis

    def column_plan(active: np.ndarray) -> dict:
        """What ``jacobian`` needs for one stage's ``active`` parameters, built once per stage."""
        if np.any(np.diff(active) <= 0):
            raise ValueError("active parameters must be sorted, the Jacobian columns follow that order")

        def local(group: int) -> np.ndarray:  # active indices inside one parameter group
            return active[(active >= ofs[group]) & (active < ofs[group + 1])] - ofs[group]

        def pose(group: int):  # columns of a per-view pose block: none, all of them (a free view) or some
            ids = local(group)
            if len(ids) in (0, 3 * n_view):
                return slice(None) if len(ids) else None
            return torch.as_tensor(ids, device=dev)

        # The active shape and expression directions, one (N, 1, k) slab per axis: three broadcast products
        # make their columns, far faster than a batched matrix product with an inner size of 3.
        basis = torch.cat([model.shape_basis[local(0)], model.expr_basis[local(1)]])
        # Prior rows: residual row k holds coefficient k (shape, then expression, then log focal).
        prior = torch.zeros(n_shape + n_expr + 1, len(active), dtype=dt, device=dev)
        cols = np.flatnonzero(active < ofs[2])
        prior[active[cols], cols] = prior_w[active[cols]]
        if np.any(active == ofs[2]):
            prior[-1, int(np.flatnonzero(active == ofs[2])[0])] = 1 / focal_sigma
        return {
            "basis": basis.permute(2, 1, 0)[:, :, None].contiguous() if len(basis) else None,  # (3, N, 1, k)
            "focal": bool(np.any(active == ofs[2])),
            "rot": pose(3),
            "trans": pose(4),
            "prior": prior,
            "index": torch.as_tensor(active, device=dev),
        }

    def jacobian(vec, rot_base, q, cam, w, plan: dict) -> torch.Tensor:
        """d residual / d vec[active], written out instead of traced by jacfwd.

        The landmarks are linear in shape and expression, so their columns are the bases turned into each
        camera. Rotation columns hold at a zero rotation update, which ``run_stage`` keeps true: every
        accepted step folds the update into ``rot_base``.
        """
        g = vec[ofs[2]]
        inv_z = 1 / cam[..., 2]
        a = (focal0 * torch.exp(g))[:, None] * inv_z * w.sqrt() / sigma  # (V, N): focal / depth, weighted
        zero = torch.zeros_like(a)
        # d(weighted pixel residual) / d(camera point): (V, N, 2, 3)
        d_cam = torch.stack(
            [
                torch.stack([a, zero, -a * cam[..., 0] * inv_z], -1),
                torch.stack([zero, a, -a * cam[..., 1] * inv_z], -1),
            ],
            -2,
        )
        cols = []
        if (basis := plan["basis"]) is not None:
            through = torch.einsum("vnij,vjk->vnik", d_cam, rot_base)  # d residual / d FLAME-frame point
            coefficients = through[..., 0, None] * basis[0]
            coefficients.addcmul_(through[..., 1, None], basis[1])
            cols.append(coefficients.addcmul_(through[..., 2, None], basis[2]))
        if plan["focal"]:  # d pixel / d log focal = focal * (X / Z, Y / Z)
            cols.append((a[..., None] * cam[..., :2])[..., None])
        n_lm = cam.shape[1]
        if plan["rot"] is not None:  # d cam / d rotation update = -[q]x, so each row becomes q x row
            turn = torch.linalg.cross(q[..., None, :].expand_as(d_cam), d_cam)
            per_view = torch.einsum("vnij,vw->vniwj", turn, eye_v).reshape(n_view, n_lm, 2, -1)
            cols.append(per_view[..., plan["rot"]])
        if plan["trans"] is not None:  # d cam / d translation = identity, for its own view only
            per_view = torch.einsum("vnij,vw->vniwj", d_cam, eye_v).reshape(n_view, n_lm, 2, -1)
            cols.append(per_view[..., plan["trans"]])
        data = torch.cat(cols, -1).reshape(n_view * n_lm * 2, -1)
        return torch.cat([data, plan["prior"]])

    def stage_steps(active: np.ndarray, c: float):
        """The two halves of an LM try on ``active``, and the buffers ``s`` they read and write.

        Within one kind of fit (``cfg`` is part of it) a stage is known by its size and robust scale.
        """
        if graphs is not None and (len(active), c) in graphs:
            return graphs[len(active), c]
        plan = column_plan(active)
        index = plan["index"]
        # Everything a graph reads lives as long as the graph: the plan too, though no one else reads it here.
        s = {"x": x.clone(), "rot": rot.clone(), "lam": torch.zeros((), dtype=dt, device=dev), "plan": plan}

        def linearize():
            q, cam, _, err = look(s["x"], s["rot"])
            s["w"], _ = weights(s["x"], s["rot"], cam, err, c)
            res = stacked(s["x"], err, s["w"])
            if cfg.jacobian == "autodiff":
                jac = torch.func.jacfwd(lambda vec: residual(vec, s["rot"], s["w"]))(s["x"])[:, index]
            else:
                jac = jacobian(s["x"], s["rot"], q, cam, s["w"], plan)
            # J^T J in float32 runs at many times the float64 rate on a consumer GPU and gives the same heads
            # (#156). The gradient J^T r and the costs stay float64, so LM converges to the same point.
            single = jac.float()
            s["jtj"], s["jtr"], s["cost"] = (single.T @ single).to(dt), jac.T @ res, 0.5 * (res @ res)

        def propose():  # the damped step from s["x"] and its cost
            damped = s["jtj"].clone()
            damped.diagonal().add_(s["lam"] * s["jtj"].diagonal().clamp_min(1e-6))
            # Cholesky in float32 of the matrix scaled to a unit diagonal, then one float64 refinement: the
            # same heads as a float64 solve and several times faster on the GPU (#156).
            d = damped.diagonal().rsqrt()
            scaled = damped * d[:, None] * d[None]
            low = torch.linalg.cholesky_ex(scaled.float())[0]
            y = torch.cholesky_solve((s["jtr"] * d).float()[:, None], low)[:, 0].to(dt)
            fix = s["jtr"] * d - scaled @ y
            y = y + torch.cholesky_solve(fix.float()[:, None], low)[:, 0].to(dt)
            x_new = s["x"].index_add(0, index, y * d, alpha=-1)
            s["rot_new"] = so3_exp(x_new[ofs[3] : ofs[4]].reshape(-1, 3)) @ s["rot"]
            x_new[ofs[3] : ofs[4]] = 0.0
            new_res = stacked(x_new, look(x_new, s["rot_new"])[3], s["w"])
            s["x_new"], s["costs"] = x_new, torch.stack([s["cost"], 0.5 * (new_res @ new_res)])

        if graphs is None:
            return linearize, propose, s
        linearize()  # a first plain run sets up the libraries before capture
        propose()
        halves = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        for graph, half in zip(halves, (linearize, propose), strict=True):
            with torch.cuda.graph(graph, pool=graphs.get("pool"), capture_error_mode="thread_local"):
                half()
            graphs["pool"] = graph.pool()  # the stages run one after another, so they share memory
        graphs[len(active), c] = halves[0].replay, halves[1].replay, s
        return graphs[len(active), c]

    def run_stage(active: np.ndarray, iters: int, c: float, rot_base: torch.Tensor) -> torch.Tensor:
        """LM on the ``active`` parameters; returns the updated base rotations (x is updated in place).

        A try waits for the GPU once, to read its old and new cost together.
        """
        nonlocal x
        lam = 1e-2
        linearize, propose, s = stage_steps(active, c)
        s["x"].copy_(x)
        s["rot"].copy_(rot_base)
        for _ in range(iters):
            linearize()
            for _ in range(10):  # raise the damping until the step helps
                s["lam"].fill_(lam)
                propose()
                cost, new_cost = s["costs"].tolist()  # the one wait
                if new_cost < cost:
                    s["x"].copy_(s["x_new"])
                    s["rot"].copy_(s["rot_new"])
                    lam = max(lam / 3, 1e-9)
                    break
                lam *= 4
            else:
                break  # no damping gave a better point: converged
            if cost - new_cost < 1e-6 * cost:
                break
        x = s["x"].clone()
        return s["rot"].clone()

    rot = run_stage(np.arange(ofs[3], ofs[5]), cfg.pose_iterations, cfg.robust_c[0], rot)
    for stage, (k, iters) in enumerate(cfg.shape_schedule, start=1):
        active = np.concatenate([np.arange(min(k, n_shape)), np.arange(ofs[1], ofs[5])])
        rot = run_stage(active, iters, cfg.robust_c[min(stage, len(cfg.robust_c) - 1)], rot)
    if model.shape_map is not None:  # the likeliest true shape for the fitted one, then the rest refitted
        n_in, n_out = model.shape_map.shape[0] - 1, model.shape_map.shape[1]
        mapped = x[:n_in] @ model.shape_map[:-1] + model.shape_map[-1]
        x[:n_shape] = 0.0
        x[:n_out] = mapped
        rot = run_stage(np.arange(ofs[1], ofs[5]), cfg.pose_iterations, cfg.robust_c[-1], rot)

    with torch.no_grad():
        _, cam, px, in_sigma = look(x, rot)
        w, vis = weights(x, rot, cam, in_sigma, cfg.robust_c[-1])
        err = (px - obs).norm(dim=-1)
        beta, psi, g, om, t = split(x)
        clear = (vis > 0.5) & (outline_w == 1) & (trust > 0)  # visible, not on the outline, not switched off
        rmse = torch.sqrt((err**2 * clear).sum(1) / clear.sum(1).clamp_min(1))
        final_cost = float(0.5 * (stacked(x, in_sigma, w) ** 2).sum())
        shape = x[ofs[0] : ofs[1]].clone()
        expr = x[ofs[1] : ofs[2]].clone()
        focal = (focal0 * torch.exp(g)).cpu().numpy()
        poses = zip(rot.cpu().numpy(), t.cpu().numpy(), strict=True)
        azimuths = np.array([azimuth_of(r, tt) for r, tt in poses])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    total = time.perf_counter() - t0
    return RawFit(
        shape=shape, expression=expr, focal_px=focal, rotation=rot.cpu().numpy(), translation=t.cpu().numpy(),
        rmse_px=rmse.cpu().numpy(), azimuth_deg=azimuths, log_focal=float(g), cost=final_cost,
        timings={"init": t_init, "optimize": total - t_init, "total": total},
    )  # fmt: skip
