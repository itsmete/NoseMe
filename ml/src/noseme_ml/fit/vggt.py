"""The face shape from SMIRK and VGGT together (DECISIONS row 33).

It is the default when the files below and SMIRK's are here (``doctor.shape_mode``); ``NOSEME_SHAPE=vggt``
asks for it, ``smirk`` or ``fit`` turns it off.

SMIRK's head of the front photo (``fit.smirk``) is the centre. VGGT-1B (Wang et al., CVPR 2025) looks at the
face in the front and both 45 degree photos at once and gives a 3D point with a confidence for every pixel.
FLAME 2023 offsets around SMIRK's head (100 shape and 20 expression components) and a similarity into VGGT's
frame are fitted to those points: the confident half of each view's face points and the points under the front
photo's landmarks. The expression offsets only take up what is not identity and are dropped: the head is
neutral.

On NoW (18 real people with 3D scans; mean of each person's median scan-to-mesh error, scaled) this head is
0.83 mm off, SMIRK's 1.01 mm and the landmark fit's 1.24 mm. VGGT's points have no metric scale, so the size
still comes from the iris, times ``SIZE_FACTOR``.

It needs, all outside Git (docs/LICENSES.md; the weights are CC BY-NC, for non-commercial use only):

* ``assets/vggt/weights/model.safetensors``: ``facebook/VGGT-1B`` on Hugging Face (about 5 GB).
* ``assets/vggt/repo``: the code, github.com/facebookresearch/vggt (its ``vggt`` package is imported from
  there).
* ``einops``, which that code imports (in ``uv.lock``; when it is not installed it is read from
  ``assets/vggt/pylib`` if that folder exists).
* everything SMIRK needs.

When something is absent, VGGT fails or there is no GPU, SMIRK's head is used as it is (and without SMIRK the
landmark fit's shape): that is said in the log, never an error.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from noseme_ml.doctor import assets_dir, shape_mode, shape_said

ENV = "NOSEME_SHAPE"
VERSION = "SMIRK em1 refined by VGGT-1B face points (FLAME 2023 offsets)"  # report.json versions.shape
WEIGHTS = "vggt/weights/model.safetensors"
REPO = "vggt/repo"
PYLIB = "vggt/pylib"
EINOPS_HOW = "uv pip install --no-deps --target <assets>/vggt/pylib einops"

VIEWS = ("front", "right45", "left45")  # the photos VGGT sees, the first one is the front
CROP_SIZE, CROP_SCALE = 518, 2.2  # VGGT's input: a square of 2.2 times the landmark box, 518 px
MAX_POINTS = 40_000  # face points kept for the fit (a fixed random subset when there are more)

N_SHAPE, N_EXPRESSION = 100, 20  # FLAME 2023 offsets fitted around SMIRK's head
PRIOR_SHAPE, PRIOR_EXPRESSION = 1600.0, 200.0  # mm^2 per unit coefficient: pulls the offsets toward zero
LANDMARK_WEIGHT = 2.0  # a landmark point counts as much as two face points
ROUNDS, WIDE_ROUNDS = 12, 3  # pairing rounds; the first ones pair points up to WIDE_MM apart
WIDE_MM, NEAR_MM = 15.0, 6.0

# A fixed factor on the iris scale, the same for everyone (issue #438). Calibrated on NoW (18 people) with the
# exported head of this pipeline: the scans want it x1.018 larger on average, but the spread is wider (sd
# 0.043), and that factor, taken leave-one-out, makes the metric error worse (1.124 -> 1.130 mm). So none is
# applied. Change it if another camera disagrees.
SIZE_FACTOR = 1.0

# The nose's own refinement to VGGT's points (``refine_nose``), after the offsets. Off by default; on with
# NOSEME_VGGT_NOSE=1. Each nose-mask vertex moves along its normal; the move fades to zero over NOSE_RINGS
# rings of vertices at the mask's edge, a Laplacian term keeps neighbours together (no folds), and a weak
# prior and a clamp keep it small. Measured on NoW (18 people, nose-only, scaled): 0.913 mm with the best
# setting taken leave-one-out, against 0.900 off; VGGT's nose points lie behind the scans' noses, so it stays
# off.
NOSE_ENV = "NOSEME_VGGT_NOSE"
NOSE_NEAR_MM = 4.0  # points farther than this from the head are not the nose's
NOSE_RINGS = 3
NOSE_SMOOTH = 8.0  # weight of the Laplacian term, per edge (a point counts 1 at most)
NOSE_PRIOR = 0.5  # 1/mm^2 per vertex in the nose core; grows toward the edge as the fade shrinks
NOSE_ROBUST_MM = 1.0  # Geman-McClure scale of the point-to-plane residuals
NOSE_MAX_MM = 2.5
NOSE_ROUNDS = 4

log = logging.getLogger(__name__)


class VggtUnavailable(RuntimeError):
    """Something VGGT needs is not on this machine. The message says what and where to get it."""


def wanted() -> bool:
    """The shape is ``vggt``: ``NOSEME_SHAPE=vggt``, or, unset, its files and SMIRK's are here
    (``doctor.shape_mode``). ``smirk`` keeps SMIRK's head, ``fit`` the landmark fit's shape."""
    return shape_mode() == "vggt"


def nose_wanted() -> bool:
    """``NOSEME_VGGT_NOSE=1``: the nose's own refinement to VGGT's points (``refine_nose``)."""
    return os.environ.get(NOSE_ENV, "").strip() == "1"


def crop_face(rgb: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """VGGT's input: the square of 2.2 times the landmark box's longer side around its center, 518 px.

    Returns the crop (518, 518, 3) uint8 and the landmarks in its pixels (N, 2).
    """
    import cv2

    xy = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, CROP_SCALE * max(x1 - x0, y1 - y0)
    a = CROP_SIZE / side
    matrix = np.array([[a, 0, CROP_SIZE / 2 - a * cx], [0, a, CROP_SIZE / 2 - a * cy]], np.float32)
    size = (CROP_SIZE, CROP_SIZE)
    crop = cv2.warpAffine(rgb, matrix, size, flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    return crop, xy * a + matrix[:, 2]


def face_mask(pixels: np.ndarray) -> np.ndarray:
    """The face in the crop: the convex hull of the 468 face landmarks, 3 px in from its edge, (518, 518)."""
    import cv2

    mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels[:468]).astype(np.int32)), 1)
    return cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool)


@dataclass(frozen=True)
class FacePoints:
    """What VGGT saw of the face, in its own frame (the front camera's) and its own scale."""

    points: np.ndarray  # (P, 3) the confident half of every view's face points
    landmarks: np.ndarray  # (478, 3) the point under each landmark of the front photo
    landmark_conf: np.ndarray  # (478,) VGGT's confidence there
    seconds: float = 0.0


def face_points(world: np.ndarray, conf: np.ndarray, pixels: list[np.ndarray]) -> FacePoints:
    """``world`` (S, 518, 518, 3) and ``conf`` (S, 518, 518) of VGGT's point head for the crops whose landmark
    pixels are ``pixels`` (S of them, the front first)."""
    parts = []
    for view, px in enumerate(pixels):
        ys, xs = np.nonzero(face_mask(px))
        points, trust = world[view, ys, xs].astype(np.float32), conf[view, ys, xs].astype(np.float32)
        parts.append(points[trust >= np.median(trust)])
    points = np.concatenate(parts).astype(np.float64)
    if len(points) > MAX_POINTS:  # the same subset for the same photos
        points = points[np.random.default_rng(0).choice(len(points), MAX_POINTS, replace=False)]
    ij = np.clip(np.round(pixels[0]).astype(int), 0, CROP_SIZE - 1)
    marks = world[0, ij[:, 1], ij[:, 0]].astype(np.float32).astype(np.float64)
    return FacePoints(points, marks, conf[0, ij[:, 1], ij[:, 0]].astype(np.float32))


@dataclass
class FlameOffsets:
    """The FLAME 2023 parts of the fit, on one device: the bases of the face vertices and of the landmarks."""

    vertex_dirs: Any  # (K, V, 3) torch float64, mm: N_SHAPE shape then N_EXPRESSION expression directions
    landmark_dirs: Any  # (K, N, 3) the same at the landmarks
    corners: Any  # (N, 3) long: each landmark's triangle
    bary: Any  # (N, 3) float64: its barycentric weights
    landmark_ids: np.ndarray  # (N,) MediaPipe number of each landmark row
    face: np.ndarray  # FLAME vertex numbers of the face

    @classmethod
    def of(cls, fitter: Any, face: np.ndarray) -> FlameOffsets:
        """From a loaded ``Fitter`` (FLAME 2023, the landmark layer) and the face vertices (FLAME masks)."""
        import torch

        model, n_vert = fitter.model, fitter.model.flame.template.shape[0]
        flame, f64 = model.flame, torch.float64
        shape = flame.shape_dirs[:N_SHAPE].reshape(-1, n_vert, 3).to(f64)
        expression = flame.expression_dirs[:N_EXPRESSION].reshape(-1, n_vert, 3).to(f64)
        marks = torch.cat([model.shape_basis[:N_SHAPE], model.expr_basis[:N_EXPRESSION]]).to(f64)
        layer = model.layer
        ids = np.asarray(fitter.landmark_ids, dtype=np.int64)
        return cls(torch.cat([shape, expression]), marks, layer.corners, layer.bary.to(f64), ids, face)


def _similarity(src, dst):
    """``s, rot, t`` with ``dst ~ s * rot @ src + t`` in the least squares sense (Umeyama), torch."""
    import torch

    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sig, vt = torch.linalg.svd(b.T @ a / len(src))
    d = torch.ones(3, dtype=src.dtype, device=src.device)
    if torch.linalg.det(u @ vt) < 0:
        d[2] = -1.0
    rot = (u * d) @ vt
    s = (sig * d).sum() / a.var(0, unbiased=False).sum()
    return s, rot, mu_d - s * rot @ mu_s


def _nearest(queries, points, chunk: int = 512):
    """For each query row, the distance to the nearest row of ``points`` and its number. Brute force on the
    device, the search in float32 around the queries' center, the distance in the input precision."""
    import torch

    center = queries.mean(0)
    q32, p32 = (queries - center).float(), (points - center).float()
    pp = (p32 * p32).sum(1)
    found = torch.cat(
        [(pp[None] - 2.0 * q32[i : i + chunk] @ p32.T).argmin(1) for i in range(0, len(q32), chunk)]
    )
    return (queries - points[found]).norm(dim=1), found


def fit_offsets(
    seen: FacePoints, base_mm: np.ndarray, flame: FlameOffsets, device: str = "cpu"
) -> np.ndarray:
    """SMIRK's head ``base_mm`` (V, 3), in the FLAME 2023 frame, with the shape offsets that bring it onto
    VGGT's points: (V, 3) mm, neutral (the expression offsets are dropped), in the same frame as ``base_mm``.

    The points are moved by a similarity onto the head (VGGT's scale is its own). Each round pairs every face
    vertex with its nearest point, keeps the pairs closer than WIDE_MM (first rounds) or NEAR_MM, solves the
    offsets in closed form (landmark points twice as heavy, a Gaussian prior), then fits the similarity anew.
    """
    return fit_offsets_and_points(seen, base_mm, flame, device)[0]


def fit_offsets_and_points(
    seen: FacePoints, base_mm: np.ndarray, flame: FlameOffsets, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """``fit_offsets``, and VGGT's points moved by the final similarity into the head's frame (P, 3) mm."""
    import torch

    f64 = dict(dtype=torch.float64, device=device)
    rows = np.flatnonzero(seen.landmark_conf[flame.landmark_ids] >= np.median(seen.landmark_conf))
    cloud = torch.as_tensor(seen.points, **f64)
    marks_seen = torch.as_tensor(seen.landmarks[flame.landmark_ids[rows]], **f64)
    base = torch.as_tensor(np.asarray(base_mm, dtype=np.float64), **f64)
    rows_t, face = torch.as_tensor(rows, device=device), torch.as_tensor(flame.face, device=device)
    corners, bary = flame.corners.to(device)[rows_t], flame.bary.to(device)[rows_t]
    marks0 = (base[corners] * bary[..., None]).sum(1)  # the landmarks on SMIRK's head
    dirs_v = flame.vertex_dirs.to(device)[:, face]  # (K, F, 3)
    dirs_l = flame.landmark_dirs.to(device)[:, rows_t]  # (K, R, 3)
    k = len(dirs_v)
    prior = torch.cat([torch.full((N_SHAPE,), PRIOR_SHAPE), torch.full((k - N_SHAPE,), PRIOR_EXPRESSION)])
    prior = torch.diag(prior).to(**f64)
    w = LANDMARK_WEIGHT**0.5
    v0 = base[face]
    coef = torch.zeros(k, **f64)
    s, rot, t = _similarity(marks_seen, marks0)
    for i in range(ROUNDS):
        moved = s * cloud @ rot.T + t
        verts = v0 + torch.einsum("k,knc->nc", coef, dirs_v)
        dist, j = _nearest(verts, moved)
        keep = dist < (WIDE_MM if i < WIDE_ROUNDS else NEAR_MM)
        a = torch.cat([dirs_v[:, keep].reshape(k, -1).T, w * dirs_l.reshape(k, -1).T])
        marks_moved = s * marks_seen @ rot.T + t
        rhs = torch.cat([(moved[j[keep]] - v0[keep]).reshape(-1), w * (marks_moved - marks0).reshape(-1)])
        coef = torch.linalg.solve(a.T @ a + prior, a.T @ rhs)
        verts = v0 + torch.einsum("k,knc->nc", coef, dirs_v)
        dist, j = _nearest(verts, moved)
        keep = dist < NEAR_MM
        on_head = torch.cat([verts[keep], marks0 + torch.einsum("k,knc->nc", coef, dirs_l)])
        s, rot, t = _similarity(torch.cat([cloud[j[keep]], marks_seen]), on_head)
    shape = coef[:N_SHAPE]
    head = base + torch.einsum("k,knc->nc", shape, flame.vertex_dirs[:N_SHAPE].to(device))
    return head.cpu().numpy(), (s * cloud @ rot.T + t).cpu().numpy()


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def refine_nose(head_mm: np.ndarray, points: np.ndarray, faces: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """``head_mm`` (V, 3) with its nose moved onto ``points`` (P, 3, the head's frame): (V, 3) mm.

    Only the vertices ``nose`` (FLAME's nose mask) move, each along its own normal by ``s``. Every point
    within NOSE_NEAR_MM of a nose vertex (its nearest vertex) asks for ``s`` = its height over that vertex's
    tangent plane, with a Geman-McClure weight (NOSE_ROBUST_MM) that IRLS updates NOSE_ROUNDS times. Against
    it: a Laplacian term over the mesh edges (NOSE_SMOOTH; the vertices outside the mask hold ``s`` = 0, so no
    fold and no step at the edge) and a prior NOSE_PRIOR / w^2, where w fades from 1 to 0 over NOSE_RINGS
    rings at the mask's edge. ``s`` is clamped to NOSE_MAX_MM. A closed-form solve per round, milliseconds.
    """
    from scipy import sparse
    from scipy.spatial import cKDTree

    head = np.asarray(head_mm, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    nose = np.unique(np.asarray(nose, dtype=np.int64))
    n_vert = len(head)
    # area-weighted vertex normals, turned to face out of the nose
    cross = np.cross(head[faces[:, 1]] - head[faces[:, 0]], head[faces[:, 2]] - head[faces[:, 0]])
    normals = np.zeros_like(head)
    for k in range(3):
        np.add.at(normals, faces[:, k], cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)
    if np.sum(normals[nose] * (head[nose] - head.mean(0))) < 0:
        normals = -normals
    # rings of the mask from its edge: 1 next to an outside vertex, then 2, 3 ...
    a, b = np.r_[faces[:, 0], faces[:, 1], faces[:, 2]], np.r_[faces[:, 1], faces[:, 2], faces[:, 0]]
    adjacent = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n_vert, n_vert))
    adjacent = ((adjacent + adjacent.T) > 0).astype(np.float64)
    inside = np.zeros(n_vert, bool)
    inside[nose] = True
    ring = np.where(inside, 0, -1)
    reached = ~inside
    for r in range(1, NOSE_RINGS + 1):
        near = (adjacent @ reached.astype(np.float64)) > 0
        new = inside & near & (ring == 0)
        ring[new] = r
        reached = reached | new
    ring[inside & (ring == 0)] = NOSE_RINGS
    fade = _smoothstep(ring[nose] / NOSE_RINGS)
    # the points each nose vertex owns, and their heights over its tangent plane
    dist, owner = cKDTree(head).query(np.asarray(points, dtype=np.float64), distance_upper_bound=NOSE_NEAR_MM)
    position = np.full(n_vert, -1)
    position[nose] = np.arange(len(nose))
    ok = np.isfinite(dist)
    ok[ok] &= inside[owner[ok]]
    rows = position[owner[ok]]
    heights = np.sum((points[ok] - head[owner[ok]]) * normals[owner[ok]], axis=1)
    # the Laplacian over the mask's edges; an edge to an outside vertex pins s toward 0
    sub = adjacent[nose][:, nose].tocoo()
    degree = np.asarray(adjacent[nose].sum(1)).ravel()
    laplace = np.diag(degree) - sub.toarray()
    prior = NOSE_PRIOR / np.maximum(fade, 1e-3) ** 2
    s = np.zeros(len(nose))
    for _ in range(NOSE_ROUNDS):
        residual = heights - s[rows]
        weight = 1.0 / (1.0 + (residual / NOSE_ROBUST_MM) ** 2) ** 2
        lhs = NOSE_SMOOTH * laplace + np.diag(prior + np.bincount(rows, weight, len(nose)))
        s = np.linalg.solve(lhs, np.bincount(rows, weight * heights, len(nose)))
    s = np.clip(s, -NOSE_MAX_MM, NOSE_MAX_MM)
    out = head.copy()
    out[nose] += s[:, None] * normals[nose]
    return out


def read_safetensors(path: str | Path) -> dict[str, Any]:
    """The tensors of a ``.safetensors`` file, read lazily from a copy-on-write map of it (CPU torch tensors).

    The format is an 8-byte header length, a JSON header (name -> dtype, shape, byte range) and the raw data.
    """
    import torch

    kinds = {
        "F32": (np.float32, None),
        "F16": (np.float16, None),
        "BF16": (np.int16, torch.bfloat16),
        "I64": (np.int64, None),
        "I32": (np.int32, None),
        "U8": (np.uint8, None),
        "BOOL": (np.bool_, None),
    }
    with open(path, "rb") as fh:
        size = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="c", offset=8 + size)
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in kinds:
            raise VggtUnavailable(f"{path}: {name} has the dtype {info['dtype']}, which is not read here")
        kind, view = kinds[info["dtype"]]
        start, end = info["data_offsets"]
        tensor = torch.from_numpy(data[start:end].view(kind)).reshape(info["shape"])
        tensors[name] = tensor.view(view) if view is not None else tensor
    return tensors


@dataclass
class VggtShape:
    """VGGT with its point head only, and the FLAME face vertices for the fit."""

    network: Any  # (S, 3, 518, 518) in 0..1 -> {"world_points", "world_points_conf"}
    face: np.ndarray
    device: str = "cuda"
    nose: np.ndarray | None = None  # FLAME's nose mask, for refine_nose (NOSEME_VGGT_NOSE=1)

    def see(self, photos: list[tuple[np.ndarray, np.ndarray]]) -> FacePoints:
        """VGGT on the face crops of ``(rgb, landmarks_px)`` photos, the front first."""
        import torch

        crops, pixels = zip(*(crop_face(rgb, landmarks) for rgb, landmarks in photos), strict=True)
        images = torch.as_tensor(np.stack(crops)).permute(0, 3, 1, 2).float().div(255).to(self.device)
        start = time.perf_counter()
        kind = "cuda" if str(self.device).startswith("cuda") else "cpu"
        try:
            with torch.no_grad(), torch.autocast(kind, dtype=torch.bfloat16):
                out = self.network(images.to(torch.bfloat16))
            world = out["world_points"][0].float().cpu().numpy()
            conf = out["world_points_conf"][0].float().cpu().numpy()
        finally:
            if kind == "cuda":
                torch.cuda.empty_cache()  # the activations' memory back to the other stages
        seen = face_points(world, conf, list(pixels))
        return FacePoints(seen.points, seen.landmarks, seen.landmark_conf, time.perf_counter() - start)

    def refine(self, head_mm: np.ndarray, photos: list, fitter: Any) -> np.ndarray:
        """SMIRK's head (V, 3) refined by VGGT's points of ``photos``: (V, 3) mm in the FLAME 2023 frame.

        ``fitter`` is the loaded ``Fitter``: its FLAME 2023 template is the frame, its bases the offsets.
        """
        from noseme_ml.fit.fitter import _moved_onto

        template = fitter.model.flame.template.double().cpu().numpy()
        base = _moved_onto(np.asarray(head_mm, dtype=np.float64), template)  # SMIRK's head in the 2023 frame
        seen = self.see(photos)
        start = time.perf_counter()
        head, points = fit_offsets_and_points(seen, base, FlameOffsets.of(fitter, self.face), self.device)
        if nose_wanted() and self.nose is not None:
            faces = fitter.model.flame.faces.cpu().numpy()
            head = refine_nose(head, points, faces, self.nose)
        log.info(
            "VGGT %.0f ms, its points fitted in %.0f ms",
            seen.seconds * 1e3,
            (time.perf_counter() - start) * 1e3,
        )
        return head

    def warmup(self, fitter: Any) -> None:
        """One refinement of the mean head on blank photos: the first real one does not pay for the set-up."""
        template = fitter.model.flame.template.double().cpu().numpy()
        self.refine(template, [_blank_photo()] * len(VIEWS), fitter)


def _blank_photo() -> tuple[np.ndarray, np.ndarray]:
    """A blank 600 x 800 photo and 478 landmarks spread over a face-sized box of it."""
    angle = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    radius = np.linspace(20, 150, 478)
    marks = np.stack([300 + radius * np.cos(angle), 400 + 1.3 * radius * np.sin(angle)], 1)
    return np.zeros((800, 600, 3), np.uint8), marks


def _einops(root: Path) -> None:
    try:
        import einops  # noqa: F401
    except ImportError:
        pylib = root / PYLIB
        if not pylib.is_dir():
            raise VggtUnavailable(f"einops is not installed and {pylib} is absent ({EINOPS_HOW})") from None
        sys.path.append(str(pylib))  # last, so nothing the environment already has is replaced
        log.warning("VGGT: einops is not installed, reading it from %s", pylib)
        try:
            import einops  # noqa: F401
        except ImportError as error:
            raise VggtUnavailable(f"einops cannot be imported, also not from {pylib}: {error}") from error


def _vggt_class(root: Path):
    """VGGT's model class from ``assets/vggt/repo``. Its ``huggingface_hub`` import only names a mixin for
    the hub's download helpers: a stand-in serves while it is imported, the weights come from the file."""
    repo = root / REPO
    if not (repo / "vggt" / "models" / "vggt.py").is_file():
        raise VggtUnavailable(
            f"{repo} holds no VGGT code (git clone https://github.com/facebookresearch/vggt)"
        )
    _einops(root)
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    hub = types.ModuleType("huggingface_hub")
    hub.PyTorchModelHubMixin = type("PyTorchModelHubMixin", (), {})
    before = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = hub
    try:
        from vggt.models.vggt import VGGT
    except ImportError as error:
        raise VggtUnavailable(f"VGGT's code cannot be imported from {repo}: {error}") from error
    finally:
        if before is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = before
    return VGGT


def load(device: str | None = None, assets: str | Path | None = None) -> VggtShape:
    """Read VGGT's code and weights. Raises ``VggtUnavailable`` naming the first thing that is absent.

    Only the aggregator (in bfloat16) and the point head are built; the camera, depth and track heads are not.
    The first run on blank crops sets up the GPU kernels (about 2 s).
    """
    root = Path(assets) if assets else assets_dir()
    weights = root / WEIGHTS
    if not weights.is_file():
        raise VggtUnavailable(f"{weights} is absent (by hand: https://huggingface.co/facebook/VGGT-1B)")
    import torch

    if device is None:
        if not torch.cuda.is_available():
            raise VggtUnavailable("VGGT needs a CUDA GPU (a 1B network: minutes per head on the CPU)")
        device = "cuda"
    network_class = _vggt_class(root)
    from noseme_ml.flame import load_masks

    masks = load_masks(root / "flame" / "FLAME_masks.pkl")
    face, nose = masks["face"], masks.get("nose")
    network = network_class(enable_camera=False, enable_depth=False, enable_track=False)
    missing = network.load_state_dict(read_safetensors(weights), strict=False).missing_keys
    if missing:
        raise VggtUnavailable(f"{weights} lacks {len(missing)} of VGGT's weights, for example {missing[0]}")
    network.aggregator.to(torch.bfloat16)  # the 1B transformer in bfloat16 (2.4 GB), the point head in fp32
    vggt = VggtShape(network.to(device).eval(), face, device, nose)
    vggt.see([_blank_photo()] * len(VIEWS))
    return vggt


_LOADED: dict[str, VggtShape | None] = {}  # one try per process: the model, or None when it is unavailable
_LOCK = threading.Lock()


def get_vggt() -> VggtShape | None:
    """The loaded VGGT, or ``None`` when it is not asked for or cannot be loaded (logged once)."""
    if not wanted():
        return None
    with _LOCK:
        if "vggt" not in _LOADED:
            try:
                _LOADED["vggt"] = load()
            except Exception as error:  # noqa: BLE001 - whatever is wrong, SMIRK's head still works
                _LOADED["vggt"] = None
                log.warning(
                    "Face shape %s, but VGGT is unavailable: %s. Using SMIRK's head as it is.",
                    shape_said(),
                    error,
                )
        return _LOADED["vggt"]


def unload() -> None:
    """Forget the loaded model (and that loading failed), so the next call tries again."""
    with _LOCK:
        _LOADED.clear()
