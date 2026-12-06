"""VGGT (facebookresearch/vggt): multi-view geometry from 3 to 5 photos, then a FLAME 2023 head fitted to it.

VGGT-1B gives a depth map, a confidence and a camera per photo, up to one unknown scale. The fit:

1. Each photo is cropped square around its image centre (so the principal point stays in the middle, as VGGT
   assumes) and resized to 518 px. The aggregator runs in bf16 to fit a 6 GB GPU; the heads in fp32.
2. Depth and cameras give one point cloud in the first camera's frame. Points inside the MediaPipe face hull
   (eroded, confident) form the scan; the front photo's landmarks are lifted through the same depth.
3. A similarity puts the scan on the FLAME mean head (landmarks first), then a few rounds of: nearest vertex,
   point-to-plane residuals with robust weights, a linear solve for the shape (and expression) coefficients
   with their prior, and a new similarity. The scan has no metric size, so the size stays with the prior.

The result is a neutral head (5023, 3) mm for ``common.given_fitter``. ``assets/vggt/`` holds ``repo/`` (git
clone), ``weights/model.pt`` or ``weights/model.safetensors`` (``facebook/VGGT-1B``) and ``pylib/`` (einops,
or in ``assets/smirk/pylib/``).
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from common import umeyama

from noseme_ml.doctor import assets_dir
from noseme_ml.flame import vertex_normals

SIDE = 518
FACE_HULL = 468  # the face mesh points; the iris points after them are left out of the hull


def _gm_weight(r: np.ndarray, c: float) -> np.ndarray:
    """Geman-McClure IRLS weight for residuals ``r`` at scale ``c``."""
    return 1.0 / (1.0 + (r / c) ** 2) ** 2


class Vggt:
    def __init__(self, device: str):
        root = assets_dir() / "vggt"
        pylibs = [root / "pylib", assets_dir() / "smirk" / "pylib"]  # einops: either place
        sys.path[:0] = [str(p) for p in [*pylibs, root / "repo"] if p.is_dir()]
        hub = types.ModuleType("huggingface_hub")
        hub.PyTorchModelHubMixin = type("PyTorchModelHubMixin", (), {})  # no hub: the weights are on disk
        sys.modules.setdefault("huggingface_hub", hub)
        from vggt.models.aggregator import _RESNET_MEAN, _RESNET_STD
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self._cameras = pose_encoding_to_extri_intri
        # Built in bf16 (2.5 GB of RAM, not 5), the heads turned back to fp32 before the weights go in; the
        # weights read from the memory-mapped file: model.pt, or the hub's model.safetensors.
        weights = root / "weights" / "model.pt"
        if weights.is_file():
            state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        else:
            from safetensors.torch import load_file

            state = load_file(str(root / "weights" / "model.safetensors"))
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = VGGT(enable_track=False)
        finally:
            torch.set_default_dtype(default)
        for head in (model.camera_head, model.point_head, model.depth_head):
            head.float()
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("track_head.")})
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            setattr(model.aggregator, name, torch.tensor(value, dtype=torch.float32).view(1, 1, 3, 1, 1))
        self.model = model.to(device).eval()
        del state
        self.device = device

    @staticmethod
    def crop(rgb: np.ndarray, landmarks_px: np.ndarray, margin: float = 1.25):
        """Square crop about the image centre that holds the face, at 518 px; and its pixel map (2, 3)."""
        h, w = rgb.shape[:2]
        center = np.array([w / 2, h / 2])
        half = margin * np.abs(landmarks_px[:FACE_HULL, :2] - center).max()
        s = SIDE / (2 * half)
        matrix = np.array([[s, 0, SIDE / 2 - s * center[0]], [0, s, SIDE / 2 - s * center[1]]])
        image = cv2.warpAffine(rgb, matrix, (SIDE, SIDE), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        return image, matrix

    @torch.no_grad()
    def predict(self, crops: list[np.ndarray]) -> dict:
        """Depth-unprojected points (S, 518, 518, 3), their confidence, and the point head's own map."""
        x = torch.as_tensor(np.stack(crops)).permute(0, 3, 1, 2).float().div(255).to(self.device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, start = self.model.aggregator(x)
        tokens = [None if t is None else t.float() for t in tokens]  # only the layers the heads read are kept
        pose = self.model.camera_head(tokens)[-1]
        depth, depth_conf = self.model.depth_head(tokens, images=x, patch_start_idx=start)
        points, points_conf = self.model.point_head(tokens, images=x, patch_start_idx=start)
        extrinsic, intrinsic = self._cameras(pose, x.shape[-2:])
        del tokens
        depth, ext, intr = (
            depth[0, ..., 0].cpu().numpy(),
            extrinsic[0].cpu().numpy(),
            intrinsic[0].cpu().numpy(),
        )
        v, u = np.mgrid[:SIDE, :SIDE].astype(float)
        world = []
        for k in range(len(crops)):  # x_cam = R x_world + t, OpenCV axes
            ray = np.stack(
                [(u - intr[k, 0, 2]) / intr[k, 0, 0], (v - intr[k, 1, 2]) / intr[k, 1, 1], np.ones_like(u)],
                -1,
            )
            cam = ray * depth[k][..., None]
            world.append((cam - ext[k, :, 3]) @ ext[k, :, :3])
        torch.cuda.empty_cache()
        return {
            "depth_points": np.stack(world),
            "depth_conf": depth_conf[0].cpu().numpy(),
            "point_map": points[0].cpu().numpy(),
            "point_conf": points_conf[0].cpu().numpy(),
            "extrinsic": ext,  # (S, 3, 4) VGGT world (the first camera) to each camera
            "intrinsic": intr,  # (S, 3, 3) in the 518 px crops
        }


def _sample(grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear samples of ``grid`` (H, W, C) at pixel positions ``xy`` (N, 2)."""
    h, w = grid.shape[:2]
    x, y = np.clip(xy[:, 0] - 0.5, 0, w - 1.001), np.clip(xy[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = grid.reshape(h, w, -1)
    top = g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx
    bottom = g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def scan_points(pred: dict, crop_landmarks: list[np.ndarray], source: str = "depth", keep: float = 0.7,
                erode_px: int = 6, max_points: int = 20000, seed: int = 0):  # fmt: skip
    """The face scan (N, 3) and the front photo's lifted landmarks (478, 3), in VGGT's frame."""
    points, conf = (
        (pred["depth_points"], pred["depth_conf"])
        if source == "depth"
        else (pred["point_map"], pred["point_conf"])
    )
    chosen = []
    for k, lm in enumerate(crop_landmarks):
        mask = np.zeros((SIDE, SIDE), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(lm[:FACE_HULL, :2].astype(np.int32)), 1)
        mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8)).astype(bool)
        c = conf[k][mask]
        good = c >= np.quantile(c, 1 - keep)
        chosen.append(points[k][mask][good])
    scan = np.concatenate(chosen)
    rng = np.random.default_rng(seed)
    if len(scan) > max_points:
        scan = scan[rng.choice(len(scan), max_points, replace=False)]
    lifted = _sample(points[0], crop_landmarks[0][:, :2])
    return scan, lifted


def _nearest(q: torch.Tensor, verts: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    return torch.cat([torch.cdist(q[i : i + chunk], verts).argmin(1) for i in range(0, len(q), chunk)])


@dataclass
class ScanFit:
    """FLAME fitted to VGGT's points: ``flame ~ scale * rotation @ vggt + translation`` (mm)."""

    neutral: np.ndarray  # (V, 3) the head with its shape only
    posed: np.ndarray  # (V, 3) with the fitted expression too: what the photos show
    scale: float
    rotation: np.ndarray
    translation: np.ndarray


def fit_flame(model, landmark_ids: np.ndarray, scan: np.ndarray, lifted: np.ndarray, *, n_shape: int = 300,
              n_expr: int = 20, rounds: int = 12, n_eff: float = 2000.0, sigma_d: float = 1.0,
              sigma_l: float = 3.0, center: np.ndarray | None = None,
              shape_prior: float = 1.0) -> ScanFit:  # fmt: skip
    """FLAME 2023 fitted to the scan; ``model`` is a ``LandmarkFlame`` with the FLAME 2023 mean template.

    ``center``: a head (V, 3) mm in the FLAME 2023 frame (SMIRK's, MICA's) whose offsets are fitted instead
    of the mean head's, pulled to it by ``shape_prior`` per unit of each shape component.
    """
    dev = model.mean.device
    flame = model.flame
    nv = flame.n_vertices
    tmpl = flame.template.double()
    lm_mean = model.mean.double()
    if center is not None:
        tmpl = torch.as_tensor(center, dtype=torch.float64, device=dev)
        lm_mean = model.layer(tmpl[None].to(flame.template.dtype))[0].double()
    basis = (
        torch.cat([flame.shape_dirs[:n_shape], flame.expression_dirs[:n_expr]]).double().reshape(-1, nv, 3)
    )
    lm_basis = torch.cat([model.shape_basis[:n_shape], model.expr_basis[:n_expr]]).double()  # (K, N, 3)
    prior = torch.cat([shape_prior * torch.ones(n_shape), 4 * torch.ones(n_expr)]).double().to(dev)
    lifted_rows = lifted[landmark_ids]  # the embedding's MediaPipe points, in its row order
    ok = np.isfinite(lifted_rows).all(1)
    s, rot, t = umeyama(lifted_rows[ok], lm_mean.cpu().numpy()[ok])
    x = torch.zeros(n_shape + n_expr, dtype=torch.float64, device=dev)
    p_scan = torch.as_tensor(scan, dtype=torch.float64, device=dev)
    p_lm = torch.as_tensor(lifted_rows, dtype=torch.float64, device=dev)
    lam_d = n_eff / len(scan)
    for _ in range(rounds):
        r_ = torch.as_tensor(s * rot, device=dev)
        t_ = torch.as_tensor(t, device=dev)
        q, ql = p_scan @ r_.T + t_, p_lm @ r_.T + t_
        verts = tmpl + torch.einsum("k,kvc->vc", x, basis)
        normals = vertex_normals(verts[None].float(), flame.faces)[0].double()
        idx = _nearest(q.float(), verts.float())
        n, v = normals[idx], verts[idx]
        r = ((q - v) * n).sum(1)
        w = torch.as_tensor(_gm_weight(r.cpu().numpy(), 2.0 * sigma_d), device=dev) * (
            (q - v).norm(dim=1) < 10
        )
        lm_now = lm_mean + torch.einsum("k,knc->nc", x, lm_basis)
        rl = (ql - lm_now).norm(dim=1)
        wl = torch.as_tensor(_gm_weight(rl.cpu().numpy(), 2.0 * sigma_l), device=dev) * torch.as_tensor(
            ok, device=dev
        )
        # linear least squares in the coefficients for these correspondences
        a_d = torch.einsum("nc,knc->nk", n, basis[:, idx])  # (N, K)
        b_d = ((q - tmpl[idx]) * n).sum(1)
        a_l = lm_basis.permute(1, 2, 0).reshape(-1, len(x))  # (N*3, K)
        b_l = (ql - lm_mean).reshape(-1)
        wd = lam_d * w / sigma_d**2
        wl3 = (wl / sigma_l**2).repeat_interleave(3)
        lhs = a_d.T @ (a_d * wd[:, None]) + a_l.T @ (a_l * wl3[:, None]) + torch.diag(prior)
        rhs = a_d.T @ (b_d * wd) + a_l.T @ (b_l * wl3)
        x = torch.linalg.solve(lhs, rhs)
        # new similarity: scan points onto their tangent-plane feet, lifted landmarks onto the model's
        verts = tmpl + torch.einsum("k,kvc->vc", x, basis)
        foot = q - (((q - verts[idx]) * n).sum(1))[:, None] * n
        lm_now = lm_mean + torch.einsum("k,knc->nc", x, lm_basis)
        src = np.concatenate([scan, lifted_rows[ok]])
        dst = np.concatenate([foot.cpu().numpy(), lm_now.cpu().numpy()[ok]])
        weight = np.concatenate([wd.cpu().numpy(), (wl / sigma_l**2).cpu().numpy()[ok]])
        s, rot, t = umeyama(src, dst, weight + 1e-12)
    return ScanFit(
        neutral=(tmpl + torch.einsum("k,kvc->vc", x[:n_shape], basis[:n_shape])).cpu().numpy(),
        posed=(tmpl + torch.einsum("k,kvc->vc", x, basis)).cpu().numpy(),
        scale=float(s),
        rotation=rot,
        translation=t,
    )


def observe(vggt: Vggt, images: list[np.ndarray], marks: list[np.ndarray]) -> tuple[dict, list[np.ndarray]]:
    """VGGT on the photos (front first: its frame) and the landmarks moved into the 518 px crops."""
    cropped = [vggt.crop(im, lm) for im, lm in zip(images, marks, strict=True)]
    crop_marks = [
        np.c_[lm[:, :2] @ m[:, :2].T + m[:, 2], lm[:, 2:]] for lm, (_, m) in zip(marks, cropped, strict=True)
    ]
    pred = vggt.predict([c for c, _ in cropped])
    pred["crop_matrix"] = np.stack([m for _, m in cropped])  # original pixels to crop pixels, (S, 2, 3)
    return pred, crop_marks


def landmark_ids(model) -> np.ndarray:
    return np.asarray(torch.as_tensor(model.layer.landmark_indices).cpu())


def fit(model, pred: dict, crop_marks: list[np.ndarray], source: str = "depth", **kwargs) -> ScanFit:
    """FLAME 2023 fitted to VGGT's face points (``model``: a ``LandmarkFlame``; ``kwargs``: ``fit_flame``)."""
    scan, lifted = scan_points(pred, crop_marks, source)
    return fit_flame(model, landmark_ids(model), scan, lifted, **kwargs)


def head(model, pred: dict, crop_marks: list[np.ndarray], source: str = "depth", **kwargs) -> np.ndarray:
    """The neutral FLAME 2023 head (V, 3) mm fitted to VGGT's face points."""
    return fit(model, pred, crop_marks, source, **kwargs).neutral
