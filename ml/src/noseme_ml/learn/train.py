"""Learn the fit's settings on synthetic heads (#74): scalars by search, one trust per landmark by unrolling.

The normal fit (``fit_views``, no gradients) runs to the end with the current trust. ``refine`` then takes the
last K Gauss-Newton steps again in plain torch, with the fit's own residual (robust, visibility and prior
weights included): each step depends on the trust, so the gradient of the head error in mm reaches it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch

from noseme_ml.eval.metrics import rigid_fit
from noseme_ml.fit.camera import project, so3_exp
from noseme_ml.fit.landmark_model import LandmarkFlame
from noseme_ml.fit.multiview import FitConfig, RawFit, fit_views
from noseme_ml.fit.observation import FitError, ViewObservation
from noseme_ml.fit.synthetic import Scene
from noseme_ml.fit.weights import geman_mcclure_weight, static_weights, visibility

SCALARS = ("sigma_rel", "shape_prior", "expression_prior", "oval_weight", "robust_c")


def refine(model: LandmarkFlame, ids, views: list[ViewObservation], raw: RawFit, cfg: FitConfig, trust, k):
    """``k`` Gauss-Newton steps of the last stage from ``raw``, differentiable in ``trust``: (shape, expr)."""
    dev, dt, n_view = model.mean.device, model.dtype, len(views)
    obs = torch.as_tensor(np.stack([v.landmarks_px[ids, :2] for v in views]), dtype=dt, device=dev)
    centers = torch.as_tensor(np.array([v.image_size for v in views]) / 2, dtype=dt, device=dev)
    focal = torch.as_tensor(raw.focal_px, dtype=dt, device=dev) / math.exp(raw.log_focal)
    sigma = cfg.sigma_rel * (obs - obs.median(dim=1, keepdim=True).values).norm(dim=-1).median(dim=1).values
    focal_sigma = cfg.focal_sigma if all(v.focal_35mm for v in views) else cfg.focal_sigma_unknown
    static = torch.as_tensor(static_weights(ids, cfg.oval_weight), dtype=dt, device=dev) * trust
    n_s, n_e = len(raw.shape), len(raw.expression)
    cut = np.cumsum([n_s, n_e, 1, 3 * n_view])
    prior = torch.tensor([cfg.shape_prior] * n_s + [cfg.expression_prior] * n_e + [focal_sigma**-2], dtype=dt)
    prior = torch.cat([prior, torch.zeros(6 * n_view, dtype=dt)]).to(dev)
    tail = torch.as_tensor(np.concatenate([[raw.log_focal], np.zeros(3 * n_view), raw.translation.ravel()]))
    x = torch.cat([raw.shape.to(dev), raw.expression.to(dev), tail.to(dev, dt)])
    rot = torch.as_tensor(raw.rotation, dtype=dt, device=dev)

    def pixels(vec, rot):
        beta, psi, g, om, t = torch.split(vec, [n_s, n_e, 1, 3 * n_view, 3 * n_view])
        cam = torch.einsum("vij,nj->vni", so3_exp(om.reshape(-1, 3)) @ rot, model.points(beta, psi))
        cam = cam + t.reshape(-1, 1, 3)
        return project(cam, (focal * torch.exp(g))[:, None, None], centers[:, None]), cam

    for _ in range(k):
        px, cam = pixels(x, rot)
        with torch.no_grad():  # the pixel Jacobian and visibility hold still; the weights carry the gradient
            jac = torch.func.jacfwd(pixels, has_aux=True)(x.detach(), rot.detach())[0].reshape(-1, len(x))
            beta, psi = x[: cut[0]].detach(), x[cut[0] : cut[1]].detach()
            normals = torch.einsum("vij,nj->vni", rot, model.normals(beta, psi))
            vis = visibility(cam, normals, *cfg.visibility)
        err = (px - obs) / sigma[:, None, None]
        w = static * vis * geman_mcclure_weight(err.norm(dim=-1), cfg.robust_c[-1]) / sigma[:, None] ** 2
        w = w[..., None].expand(-1, -1, 2).reshape(-1)
        hess = jac.T @ (w[:, None] * jac) + torch.diag(prior)
        x = x - torch.linalg.solve(hess, jac.T @ (w * (px - obs).reshape(-1)) + prior * x)
        rot = so3_exp(x[cut[2] : cut[3]].reshape(-1, 3)) @ rot
        x = torch.cat([x[: cut[2]], torch.zeros(3 * n_view, dtype=dt, device=dev), x[cut[3] :]])
    return x[: cut[0]], x[cut[0] : cut[1]]


def head_error(model: LandmarkFlame, shape, expression, truth: np.ndarray, regions: dict, nose_weight: float):
    """Mean vertex error (mm) on the face plus ``nose_weight`` x on the nose, rigidly aligned on the face."""
    pred = model.vertices(shape, expression)
    face, nose = regions["face"], regions["nose"]
    rot, shift = rigid_fit(pred[face].detach().cpu().numpy(), truth[face])  # the alignment holds still
    moved = pred @ torch.as_tensor(rot.T, dtype=pred.dtype, device=pred.device) + pred.new_tensor(shift)
    dist = (moved - pred.new_tensor(truth)).norm(dim=-1)
    return dist[face].mean() + nose_weight * dist[nose].mean()


def train_trust(model, ids, train: list[Scene], cfg: FitConfig, score: Callable, regions: dict, *, epochs=10,
                batch=8, lr=0.05, k=3, nose_weight=1.0, decay=1e-3, seed=0, log=print):  # fmt: skip
    """Adam on log-trust (mean 1, softmax); returns the trust with the best ``score`` (validation)."""
    u = torch.zeros(len(ids), dtype=model.dtype, device=model.mean.device, requires_grad=True)
    opt, rng = torch.optim.Adam([u], lr=lr), np.random.default_rng(seed)
    best = (score(np.ones(len(ids))), np.ones(len(ids)))
    log(f"epoch 0 validation {best[0]:.4f}")
    for epoch in range(1, epochs + 1):
        order, total = rng.permutation(len(train)), 0.0
        for start in range(0, len(order), batch):
            opt.zero_grad()
            for i in order[start : start + batch]:
                trust = len(ids) * torch.softmax(u, 0)
                try:
                    raw = fit_views(train[i].views, model, ids, cfg, trust.detach())
                except FitError:
                    continue
                shape, expression = refine(model, ids, train[i].views, raw, cfg, trust, k)
                loss = head_error(model, shape, expression, train[i].vertices, regions, nose_weight) / batch
                loss.backward()
                total += float(loss.detach()) * batch
            (decay * u.pow(2).mean()).backward()
            opt.step()
        trust = (len(ids) * torch.softmax(u, 0)).detach().cpu().numpy()
        best = min(best, (score(trust), trust), key=lambda b: b[0])
        log(f"epoch {epoch} train {total / len(train):.4f} best validation {best[0]:.4f}")
    return best[1]


def search_scalars(score: Callable[[FitConfig], float], cfg: FitConfig, factors=(0.5, 0.7, 1.4, 2.0),
                   rounds=2, log=print) -> FitConfig:  # fmt: skip
    """Coordinate search over ``SCALARS`` by factors of the current value; keeps a change only if it helps."""
    best = score(cfg)
    for _ in range(rounds):
        for name in SCALARS:
            base, old = cfg, getattr(cfg, name)
            for f in factors:
                trial = replace(base, **{name: tuple(c * f for c in old) if name == "robust_c" else old * f})
                if (s := score(trial)) < best:
                    best, cfg = s, trial
                    log(f"{name} x{f}: {best:.4f}")
    return cfg
