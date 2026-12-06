"""Hair as layers of locks laid on the head: the head itself never moves.

``hair.grow_hair`` gives the hair's outer surface, as far as the photos show hair. Here that volume is filled
with locks: flat strands that start low in the hair and rise to its surface, each lying over the roots of
the locks further along the hair's flow, as roof shingles do. A lock tapers to a tip, is rounded across, has
an underside, and has its own length, width, sway and height, so the surface has steps and the outline is
uneven.

The layout lives on a flat map of the scalp (as ``strands``: a point's distance from the map's middle is its
distance from the crown over the head, its angle is its direction from the crown).

- Flow (``_flow``): where the texture's hair has a clear direction (its strands, read from the photos), the
  locks follow it: a parting or a fringe combed to one side. Elsewhere hair runs outward from the crown,
  turned by a whorl near it, as the made-up strands of ``strands`` do.
- Geometry (``hair_locks``): lock roots stand in rings around the crown. Each lock's middle line is walked
  along the flow; its vertices are points of the map, lifted off the fitted head toward the hair's outer
  surface. A vertex's texture coordinate is the scalp's under it, so a lock shows the photo's own hair.
  A lock ends where the texture's hair ends; a few run on as thin wisps over the skin. Toward the hairline
  the hair is thin, so it meets the skin softly. No lock vertex leaves the person's outline in any photo.
- Shade (``lock_shade``): the locks are drawn into the texture, the uppermost on top: darker toward a
  lock's sides and on the layers seen between locks, darkest on the bare scalp, with streaks along each
  lock. The shade fades out toward the hairline.

The first vertices of the result are the template's split vertices at the fitted head, in order
(docs/ML_INTERFACE.md section 1). A head without hair gets no locks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.hair import _off_person_mm
from noseme_ml.texture.strands import CROWN
from noseme_ml.texture.texels import TexelMap


@dataclass(frozen=True)
class LockSettings:
    ring_mm: float = 14.0  # the rings of lock roots are this far apart, from the crown outward
    length_mm: float = 75.0  # a lock's length: more than four rings, so the layers overlap
    width_mm: float = 12.5  # a lock's width at its widest
    crown_locks: int = 9  # locks that fan out from the crown itself
    whorl: float = 0.7  # radians the hair is turned off straight outward at the crown, fading over whorl_mm
    whorl_mm: float = 30.0
    wave_mm: tuple[float, float] = (2.0, 40.0)  # a lock sways this far to each side, once over this length
    tip_lift: tuple[float, float] = (
        -0.05,
        0.3,
    )  # a tip lies this share of the depth under or over the surface
    rows: int = 6  # segments along a lock
    walk_steps: int = 24  # steps of the walk along the flow that draws a lock's middle line
    depth: float = 0.6  # a lock's root lies this share of the hair's thickness under its surface
    depth_mm: tuple[float, float] = (2.0, 12.0)  # and no less and no more than this
    min_lift_mm: float = 0.8  # no lock vertex is nearer to the head than about this
    thin_mm: float = 2.0  # hair the texture shows where no thickness was measured is this thick
    round_mm: float = 1.2  # a lock's middle stands this far above its sides (half that in thin hair)
    side_trim: float = 0.4  # hair on the sides of the head is this much flatter than measured: no mushroom
    overhang_mm: tuple[float, float] = (0.0, 3.0)  # how far a tip runs past the hairline
    wisps: float = 0.25  # this share of the locks the hairline cuts run on as a wisp, half as wide
    wisp_mm: tuple[float, float] = (4.0, 9.0)  # this far over the skin
    min_length_mm: float = 12.0  # a lock cut shorter than this by the hairline is left out
    edge_locks_mm: tuple[float, float, float] = (20.0, 5.0, 7.0)  # the front hairline's own row of short thin
    # locks: at most this long, at least this long, this far apart; they lie on the hair's surface
    ceiling_mm: float = 0.5  # a lock vertex may land this far off the person in a photo, no further
    min_hair_mm: float = 0.5  # a vertex with less hair than this is skin
    # The flow read from the texture.
    follow: float = 0.9  # how far the locks follow a clear direction of the texture's hair (0: never)
    flow_cell_mm: float = 0.75  # the map is read at this size
    flow_grid_mm: float = 3.0  # and the direction is kept at this size
    flow_blur_mm: float = 8.0  # a direction is that of the strands this near
    flow_edge_mm: float = 5.0  # no direction is read this near the hair's edge
    clear_flow: tuple[float, float] = (0.12, 0.4)  # how alike the strands near a spot run: none, full weight
    # Baked shade: factors on the texture's color.
    gap_shade: float = 0.55  # the bare scalp between locks
    top_level: float = 0.8  # a lock this near the surface is a top one: not darkened
    under_shade: float = 0.45  # how much darker the deepest layer is than the top one
    side_shade: float = 0.22  # how much darker a lock's very side is than its middle
    tip_light: float = 0.06  # how much lighter a lock's tip is than its root
    streak: float = 0.07  # strands along a lock, lighter and darker by this much
    edge_mm: float = 6.0  # the shade fades out over this distance from the hairline
    light_hair: float = 0.6  # the share of the shade that light hair keeps (dark hair keeps all)


@dataclass(frozen=True)
class Locks:
    points: np.ndarray  # (N + M, 3) mm: the template's split vertices at the fitted head, then the locks
    normals: np.ndarray  # (N + M, 3)
    uv: np.ndarray  # (N + M, 2)
    faces: np.ndarray  # (F', 3)
    cfg: LockSettings
    drawn_uv: np.ndarray  # (D, 3, 2) the upper faces of the locks on the UV map
    drawn: (
        np.ndarray
    )  # (D, 3, 4) at their corners: level, place across (-1..1), along (0..1), the lock's number
    mm_per_uv: float  # the scalp's size on the UV map

    @property
    def shell(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.points, self.normals, self.uv, self.faces


def _width(u):
    """A lock's width (1 at its widest) at share ``u`` of its length: narrower at the root, a tip at 1."""
    return (1 - u**3) ** 0.75 * (0.75 + 0.25 * (u / 0.3).clip(0, 1))


def _rise(along, crown):
    """A lock's level (0: deepest, 1: on the hair's surface) at ``along``, its distance from the root in
    full lock lengths. The crown's own locks lie on the surface: nothing covers them."""
    level = along.clip(0, 1) ** 0.7
    return np.where(crown, np.maximum(level, 0.85), level)


def scalp_map(points: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """(N, 2) mm: ``points`` (N, 3) on the flat map of the scalp around the crown."""
    axis = np.asarray(CROWN) / np.linalg.norm(CROWN)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(axis, e1)
    q = points - center
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    far = np.arccos(np.clip(q @ axis, -1, 1)) * radius
    angle = np.arctan2(q @ e2, q @ e1)
    return np.stack([far * np.cos(angle), far * np.sin(angle)], 1)


def _outward(at, cfg: LockSettings):
    """(..., 2) the hair's direction at map points (..., 2) when the photos say nothing: outward from the
    crown, turned by the whorl. Numpy or torch."""
    lib = np if isinstance(at, np.ndarray) else torch
    far = (at**2).sum(-1) ** 0.5
    out = at / far.clip(1e-6, None)[..., None]
    angle = cfg.whorl * lib.exp(-far / cfg.whorl_mm)
    cos, sin = lib.cos(angle), lib.sin(angle)
    return lib.stack([cos * out[..., 0] - sin * out[..., 1], sin * out[..., 0] + cos * out[..., 1]], -1)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (C, H, W), zero outside."""
    radius = max(1, int(3 * sigma + 0.5))
    taps = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=x.device) / sigma) ** 2)
    taps = (taps / taps.sum()).to(x.dtype)
    c = x.shape[0]
    x = F.conv2d(x[None], taps.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, radius), groups=c)
    return F.conv2d(x, taps.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(radius, 0), groups=c)[0]


def _flow(
    at: torch.Tensor, tone: torch.Tensor, hair: torch.Tensor, reach_mm: float, cfg: LockSettings
) -> tuple[np.ndarray, float, float]:
    """The hair's direction over the scalp map, from the texture: (grid (G, G, 2) of unit vectors, the
    map's half width in mm, the grid's cell in mm); grid[row, column] is at y, x. ``at`` (T, 2) are texels
    on the map, ``tone`` (T,) their brightness, ``hair`` (T,) how much each is hair.

    The brightness of the hair is laid out on the map. Strands are lines in it: brightness changes across
    them and not along them, so the direction near a spot is the one the brightness changes least in (a
    structure tensor). That direction has no head or tail. Its sign is the one that agrees with the flow
    around it, starting from the flow outward from the crown; and where the strands near a spot do not
    agree on a direction (curls, a blur, no hair), the flow stays the outward one."""
    half = reach_mm + 12.0
    n = int(2 * half / cfg.flow_cell_mm)
    cell = 2 * half / n
    place = ((at + half) / cell).long().clamp(0, n - 1)
    flat = place[:, 1] * n + place[:, 0]
    total = torch.zeros(n * n, device=at.device).index_add_(0, flat, tone * hair)
    count = torch.zeros(n * n, device=at.device).index_add_(0, flat, hair)
    known = (count > 0.5).float().view(1, n, n)
    image = (total / count.clamp_min(1e-6)).view(1, n, n) * known
    image = _blur(image, 1.0) / _blur(known, 1.0).clamp_min(1e-6)
    # The hair's edge is no strand: off the hair the map holds the hair's tone around, so there is no step
    # in brightness there, and the direction is only read a few mm inside the hair.
    wide = cfg.flow_blur_mm / cell
    image = torch.where(known > 0, image, _blur(image * known, wide) / _blur(known, wide).clamp_min(1e-6))
    inset = 2 * max(1, round(cfg.flow_edge_mm / cell)) + 1
    sure = (F.avg_pool2d(known[None], inset, 1, inset // 2)[0] > 0.99).float()
    gx = (image[:, :, 2:] - image[:, :, :-2])[:, 1:-1]
    gy = (image[:, 2:, :] - image[:, :-2, :])[:, :, 1:-1]
    sure = sure[:, 1:-1, 1:-1]
    k = max(1, round(cfg.flow_grid_mm / cell))
    tensor = torch.cat([gx * gx, gx * gy, gy * gy, torch.ones_like(gx)]) * sure
    tensor = _blur(F.avg_pool2d(tensor[None], k, k)[0], cfg.flow_blur_mm / (k * cell))
    xx, xy, yy, weight = tensor
    axis = 0.5 * torch.atan2(2 * xy, xx - yy) + torch.pi / 2  # along the strands: across the change
    axis = torch.stack([axis.cos(), axis.sin()], -1)
    clear = ((xx - yy) ** 2 + 4 * xy**2).sqrt() / (xx + yy).clamp_min(1e-12)
    lo, hi = cfg.clear_flow
    trust = cfg.follow * ((clear - lo) / (hi - lo)).clamp(0, 1) * (2 * weight).clamp(0, 1)
    g = xx.shape[0]
    middle = (torch.arange(g, device=at.device) + 0.5) * k * cell + cell - half  # the grid starts one cell in
    outward = _outward(torch.stack(torch.meshgrid(middle, middle, indexing="xy"), -1), cfg)
    flow = outward
    for _ in range(4):
        around = _blur(flow.permute(2, 0, 1), 2.0).permute(1, 2, 0)
        sign = torch.where((axis * around).sum(-1) < 0, -1.0, 1.0)
        flow = F.normalize((1 - trust)[..., None] * outward + (trust * sign)[..., None] * axis, dim=-1)
    flow = F.normalize(_blur(flow.permute(2, 0, 1), 1.5).permute(1, 2, 0), dim=-1)
    return flow.cpu().numpy().astype(np.float64), half - cell, k * cell


class _Finder:
    """Which triangle of a flat mesh a point lies in."""

    def __init__(self, xy: np.ndarray, faces: np.ndarray):
        self.faces, self.tri = faces, xy[faces]
        self.tree = cKDTree(self.tri.mean(1))

    def __call__(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(face (P,), weights of its corners (P, 3), inside (P,)). A point in no triangle gets the
        nearest one, with its weights clipped."""
        k = min(12, len(self.faces))
        near = self.tree.query(at, k=k)[1].reshape(len(at), k)
        a, b, c = (self.tri[near, i] for i in range(3))  # (P, k, 2)

        def cross(u, v):
            return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

        den = cross(b - a, c - a)
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        p = at[:, None]
        w1, w2 = cross(p - a, c - a) / den, cross(b - a, p - a) / den
        w = np.stack([1 - w1 - w2, w1, w2], -1)  # (P, k, 3)
        best = np.argmax(w.min(-1), axis=1)
        rows = np.arange(len(at))
        w = w[rows, best]
        inside = w.min(1) > -1e-3
        w = np.clip(w, 0, 1)
        return near[rows, best], w / w.sum(1, keepdims=True), inside


def _hair_image(texels: TexelMap, hair: torch.Tensor) -> np.ndarray:
    """(S, S) bool, rows as in the PNG: where the texture is hair for sure. A few texels in from the hair's
    edge, where a texel is half skin; the gaps between the UV map's pieces count as hair."""
    size = texels.size
    image = torch.ones(size * size, device=hair.device)
    image[torch.as_tensor(np.asarray(texels.index), dtype=torch.long, device=hair.device)] = hair
    margin = max(1, size // 512)
    image = -F.max_pool2d(-image.view(1, 1, size, size), 2 * margin + 1, 1, margin)
    return (image[0, 0] > 0.5).cpu().numpy()


def _on_image(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """(P,) the value of ``image`` (S, S), rows as in the PNG, at ``uv`` (P, 2)."""
    size = len(image)
    col = np.clip((uv[:, 0] * size).astype(int), 0, size - 1)
    row = np.clip(((1 - uv[:, 1]) * size).astype(int), 0, size - 1)
    return image[row, col]


def hair_locks(
    mesh: UVMesh,
    vertices_mm: np.ndarray,
    grown_mm: np.ndarray,
    thickness_mm: np.ndarray,
    scalp: np.ndarray,
    texels: TexelMap | None = None,
    hair: torch.Tensor | None = None,
    tone: torch.Tensor | None = None,
    views: list[tuple[np.ndarray, object]] | None = None,
    settings: LockSettings | None = None,
) -> Locks | None:
    """The head with its hair as locks, or ``None`` for a head without hair. ``vertices_mm`` (V, 3) is the
    fitted head, ``grown_mm`` (V, 3) the hair's outer surface on it (``hair.grow_hair``), ``thickness_mm``
    (V,) the hair's thickness, ``scalp`` (V,) where hair can be, ``views`` the photos as (classes, camera).
    With the texture (``texels``, and per texel ``hair``, how much it is hair, and ``tone``, its brightness)
    the locks end at the texture's hairline and follow its strands; without, the vertices with hair say
    where hair is and it runs outward from the crown."""
    cfg = settings or LockSettings()
    haired = thickness_mm > cfg.min_hair_mm
    if not haired.any():
        return None
    rng = np.random.default_rng(0)
    source, faces = np.asarray(mesh.source), np.asarray(mesh.faces)
    flame_faces = source[faces]
    n_flame = len(vertices_mm)
    normals = np.asarray(trimesh.Trimesh(vertices_mm, flame_faces, process=False).vertex_normals)

    # The map is valid on the scalp and one ring of triangles around it, where the tips hang.
    pairs = np.concatenate([flame_faces[:, [0, 1]], flame_faces[:, [1, 2]], flame_faces[:, [2, 0]]])
    links = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_flame, n_flame))
    zone = scalp | ((links + links.T) @ scalp.astype(float) > 0)
    center = vertices_mm[scalp].mean(0)
    radius = float(np.linalg.norm(vertices_mm[scalp] - center, axis=1).mean())
    xy = scalp_map(vertices_mm, center, radius)[source]
    tri = xy[faces]
    ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    usable = zone[flame_faces].all(1)
    usable &= area * np.sign(np.median(area[usable])) > 1e-6  # the map folds under the ears: not there
    find = _Finder(xy, faces[usable])
    corner = vertices_mm[flame_faces[usable]]
    solid = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
    on_uv = mesh.uv[faces[usable]]
    ab, ac = on_uv[:, 1] - on_uv[:, 0], on_uv[:, 2] - on_uv[:, 0]
    flat = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    mm_per_uv = float(np.sqrt(np.median(solid / np.maximum(flat, 1e-12))))

    # Hair the texture shows where no thickness was measured (short hair at the temples) is a thin layer.
    lift = np.maximum(thickness_mm, cfg.thin_mm)
    out = grown_mm - vertices_mm
    fields = np.concatenate(
        [vertices_mm, normals, out, lift[:, None], haired[:, None].astype(float)], axis=1
    )[source]

    def on_head(at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        face, weights, inside = find(at)
        corners = find.faces[face]
        uv = (weights[..., None] * mesh.uv[corners]).sum(1)
        return (weights[..., None] * fields[corners]).sum(1), uv, inside

    reach = float(np.linalg.norm(xy[haired[source]], axis=1).max())
    hair_image, grid = None, None
    if texels is not None and hair is not None:
        hair_image = _hair_image(texels, hair)
        if tone is not None and cfg.follow > 0:
            corners = torch.as_tensor(np.asarray(texels.corners), dtype=torch.long, device=hair.device)
            inside = torch.as_tensor(zone[source], device=hair.device)[corners].all(1)
            bary = torch.as_tensor(np.asarray(texels.bary), dtype=torch.float32, device=hair.device)[inside]
            where = torch.as_tensor(xy, dtype=torch.float32, device=hair.device)[corners[inside]]
            grid = _flow((bary[..., None] * where).sum(1), tone[inside], hair[inside], reach, cfg)

    def direction(at: np.ndarray) -> np.ndarray:
        outward = _outward(at, cfg)
        if grid is None:
            return outward
        flow, half, cell = grid
        g = len(flow)
        place = (at + half) / cell - 0.5
        known = ((place >= 0) & (place <= g - 1)).all(1)
        place = np.clip(place, 0, g - 1 - 1e-6)
        base = place.astype(int)
        t = place - base
        read = 0.0
        for dy, dx in np.ndindex(2, 2):
            weight = np.where(dx, t[:, 0], 1 - t[:, 0]) * np.where(dy, t[:, 1], 1 - t[:, 1])
            read = read + weight[:, None] * flow[base[:, 1] + dy, base[:, 0] + dx]
        size = np.linalg.norm(read, axis=1, keepdims=True)
        return np.where(known[:, None] & (size > 0.2), read / np.maximum(size, 1e-9), outward)

    # The roots: rings around the crown, as many locks in each as its way around the head holds.
    rings = max(1, int(np.ceil(reach / cfg.ring_mm)))
    far = np.arange(rings) * cfg.ring_mm
    far[0] = 3.0
    around = 2 * np.pi * radius * np.sin(np.clip((far + cfg.ring_mm) / radius, 0, np.pi / 2))
    count = np.maximum(cfg.crown_locks, np.round(around / cfg.width_mm)).astype(int)
    count[0] = cfg.crown_locks
    ring = np.repeat(np.arange(rings), count)
    spot = np.concatenate([np.arange(c) for c in count])
    angle = (
        (spot + rng.uniform(0, 1, rings)[ring] + rng.uniform(-0.2, 0.2, len(ring))) * 2 * np.pi / count[ring]
    )
    start = far[ring, None] * np.stack([np.cos(angle), np.sin(angle)], 1)
    length = cfg.length_mm * rng.uniform(0.7, 1.3, len(ring))
    half_mm = 0.55 * cfg.width_mm * rng.uniform(0.75, 1.0, len(ring))
    wave, level = rng.uniform(0, 2 * np.pi, len(ring)), rng.uniform(-0.08, 0.08, len(ring))
    tip = rng.uniform(*cfg.tip_lift, len(ring))
    # And the front hairline's own row: short, thin locks set closely, kept only where they reach the
    # hairline. They close the hair's front, so no bare band of scalp shows under the longer locks' tips.
    longest, shortest, apart = cfg.edge_locks_mm
    far = np.arange(0.5 * apart, reach, apart)
    around = 2 * np.pi * radius * np.sin(np.clip(far / radius, 0, np.pi / 2))
    count = np.maximum(3, np.round(around / apart)).astype(int)
    row = np.repeat(np.arange(len(far)), count)
    angle = (
        (np.concatenate([np.arange(c) for c in count]) + rng.uniform(0, 1, len(row))) * 2 * np.pi / count[row]
    )
    start = np.concatenate([start, far[row, None] * np.stack([np.cos(angle), np.sin(angle)], 1)])
    short = np.r_[np.zeros(len(ring), bool), np.ones(len(row), bool)]
    ring = np.r_[ring, np.full(len(row), -1)]
    length = np.r_[length, longest * rng.uniform(0.7, 1.0, len(row))]
    half_mm = np.r_[half_mm, 0.5 * apart * rng.uniform(0.6, 1.0, len(row))]
    wave, level = (
        np.r_[wave, rng.uniform(0, 2 * np.pi, len(row))],
        np.r_[level, rng.uniform(-0.05, 0.05, len(row))],
    )
    tip = np.r_[tip, np.zeros(len(row))]
    is_front = on_head(start)[0][:, 5] > 0.3  # the head's normal looks forward there
    near = ~short | is_front
    ring, start, short, length, half_mm, wave, level, tip = (
        x[near] for x in (ring, start, short, length, half_mm, wave, level, tip)
    )

    # Each lock's middle line: a walk along the flow from its root. A lock never turns back on itself.
    steps = cfg.walk_steps
    line = np.zeros((len(ring), steps + 1, 2))
    line[:, 0] = start
    heading = direction(start)
    for i in range(steps):
        stride = (length / steps)[:, None]
        ahead = direction(line[:, i] + 0.5 * stride * heading)
        ahead = np.where((ahead * heading).sum(1, keepdims=True) < 0, -ahead, ahead)
        heading = ahead
        line[:, i + 1] = line[:, i] + stride * heading

    def on_line(lines: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points (m, P, 2) at ``share`` (m, P) of the way along ``lines`` (m, steps + 1, 2), and the
        unit direction of the line there."""
        place = np.clip(share, 0, 1) * steps
        base = np.minimum(place.astype(int), steps - 1)
        rows = np.arange(len(lines))[:, None]
        a, b = lines[rows, base], lines[rows, base + 1]
        along = b - a
        return a + (place - base)[..., None] * along, along / np.maximum(
            np.linalg.norm(along, axis=-1, keepdims=True), 1e-9
        )

    # Where the hairline cuts each lock: along its middle line from the root while there is hair.
    walk = np.linspace(0.0, 1.0, steps + 1)
    got, uv, inside = on_head(line.reshape(-1, 2))
    is_hair = (got[:, 10] > 0.5) & inside
    if hair_image is not None:  # the texture's own hairline: a lock's color is the texture under it
        is_hair = inside & _on_image(hair_image, uv)
    run = np.cumprod(is_hair.reshape(len(ring), -1), axis=1).sum(1)  # samples of hair from the root
    hair_end = walk[np.maximum(run - 1, 0)]
    wisp = (run < len(walk)) & (rng.uniform(0, 1, len(ring)) < cfg.wisps)
    over = np.where(wisp, rng.uniform(*cfg.wisp_mm, len(ring)), rng.uniform(*cfg.overhang_mm, len(ring)))
    end = np.where(run == len(walk), 1.0, np.minimum(hair_end + over / length, 1.0))
    half_mm = np.where(wisp, 0.5 * half_mm, half_mm)
    keep = (run >= 2) & (end * length >= np.where(short, shortest, cfg.min_length_mm))
    keep &= ~short | (run < len(walk))
    if not keep.any():
        return None
    ring, line, length, half_mm, end, hair_end, short = (
        x[keep] for x in (ring, line, length, half_mm, end, hair_end, short)
    )
    wave, level, tip = wave[keep], level[keep], tip[keep]

    # The upper side's vertices: ``rows`` rows of three (side, middle, side), then the tip.
    m = len(ring)
    steps_u = (np.arange(cfg.rows) / (cfg.rows - 0.4)) ** 0.9  # the rows lie closer toward the tip
    u = np.r_[np.repeat(steps_u, 3), 1.0]  # (P,) share of the lock's own length
    across = np.r_[np.tile([-1.0, 0.0, 1.0], cfg.rows), 0.0]
    along = u[None] * end[:, None]  # (m, P) share of the full length
    reach_mm, period = cfg.wave_mm
    sway = reach_mm * (
        np.sin(2 * np.pi * along * length[:, None] / period + wave[:, None]) - np.sin(wave)[:, None]
    )
    aside = sway + across[None] * half_mm[:, None] * _width(u)[None]  # mm to the side of the middle line

    def beside(share: np.ndarray) -> np.ndarray:
        """Map points (m, P, 2): ``aside`` of the middle line at ``share`` of its length. The map is
        stretched around the head far from the crown: a step around it is longer there."""
        middle, heading = on_line(line, share)
        side = np.stack([-heading[..., 1], heading[..., 0]], -1)
        far = np.linalg.norm(middle, axis=-1)
        around = np.abs(side[..., 0] * middle[..., 1] - side[..., 1] * middle[..., 0]) / np.maximum(far, 1e-6)
        angle = np.clip(far / radius, 1e-3, 2.6)
        stretch = 1 + (np.clip(angle / np.sin(angle), 1, 2.5) - 1) * around
        return middle + side * (aside * stretch)[..., None]

    got, _, _ = on_head(beside(along).reshape(-1, 2))
    foot, normal, toward, high = got[:, :3], got[:, 3:6], got[:, 6:9], got[:, 9]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    # Texture: the scalp's under the vertex, but never past the lock's last hair, and on the lock's own side
    # of the head's middle line (the template's UV map is cut there, and both sides hold the same hair).
    held = np.minimum(along, np.maximum(hair_end - 3.0 / length, 0.0)[:, None])
    uv_at = beside(held).reshape(-1, 2)
    own = np.repeat(on_head(on_line(line, 0.5 * end[:, None])[0][:, 0])[1][:, 0], len(u))
    low = mesh.uv[:, 0] < 0.25  # the cut's two sides are the map's two halves: which is which
    low_side = np.sign(np.median(xy[low & zone[source], 0])) if (low & zone[source]).any() else 1.0
    side = np.where(own < 0.5, low_side, -low_side)
    uv = on_head(uv_at)[1]
    for _ in range(4):  # a vertex across the cut reads the mirrored spot on the lock's own side
        other = np.abs(uv[:, 0] - own) > 0.2
        if not other.any():
            break
        uv_at[other, 0] = side[other] * (np.abs(uv_at[other, 0]) + 3.0)
        uv[other] = on_head(uv_at[other])[1]
    if hair_image is not None:  # a vertex over skin takes the color at the lock's middle, or nearer the root
        uv = uv.reshape(m, len(u), 2)
        ok = _on_image(hair_image, uv.reshape(-1, 2)).reshape(m, len(u))
        mid = np.r_[np.repeat(3 * np.arange(cfg.rows) + 1, 3), 3 * cfg.rows - 2]  # each vertex's row middle
        for _ in range(cfg.rows + 1):
            uv = np.where(ok[..., None], uv, uv[:, mid])
            ok = ok | ok[:, mid]
            mid = np.maximum(mid - 3, 1)
        uv = uv.reshape(-1, 2)

    # Height: a lock rises from under the layers above it to the hair's surface. Tips stand off it only on
    # top of the head, and the sides of the head are flatter: the hair is no wider than the photos show.
    upward = np.clip(normal[:, 1], 0, 1)
    rise = (
        _rise(along * length[:, None] / cfg.length_mm, (ring[:, None] == 0) | short[:, None]) + level[:, None]
    )
    rise = rise.reshape(-1) + np.repeat(tip, len(u)) * np.tile(u**2, m) * upward
    depth = np.clip(cfg.depth * high, *cfg.depth_mm)
    size = np.linalg.norm(toward, axis=1)
    toward = toward + normal * np.maximum(high - size, 0.0)[:, None]
    toward = toward * (1 - cfg.side_trim * normal[:, 0] ** 2)[:, None]
    size = np.maximum(np.linalg.norm(toward, axis=1), 1e-6)
    share = np.clip(1 - depth * (1 - rise) / size, 0.0, 1.1)
    rounded = cfg.round_mm * np.tile(_width(u) * (1 - 1.6 * np.abs(across)), m) * np.clip(high / 6.0, 0.5, 1)
    move = toward * share[:, None] + normal * rounded[:, None]
    if views:  # the photos' outlines are a ceiling for every vertex
        shares = np.linspace(1.0, 0.0, 11)
        tries = foot[:, None] + shares[None, :, None] * move[:, None]
        allowed = np.ones(tries.shape[:2], bool)
        for classes, cam in views:
            allowed &= _off_person_mm(classes, cam, tries) <= cfg.ceiling_mm
        allowed[:, -1] = True
        held_back = shares[np.argmax(allowed, axis=1)].reshape(m, -1)
        rows_back = held_back[:, : 3 * cfg.rows].reshape(m, cfg.rows, 3).min(2, keepdims=True)  # a row as one
        held_back[:, : 3 * cfg.rows] = np.broadcast_to(rows_back, (m, cfg.rows, 3)).reshape(m, -1)
        move = move * held_back.reshape(-1)[:, None]
    # Never on the head itself, and where the ceiling presses the layers flat they still lie in their order.
    floor = cfg.min_lift_mm * (0.5 + rise.clip(0, 1.3))
    low = (move * normal).sum(1) < floor
    move[low] += normal[low] * (floor[low] - (move[low] * normal[low]).sum(1))[:, None]
    points = foot + move

    per = len(u)
    r0 = 3 * np.arange(cfg.rows - 1)[:, None]
    quads = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])  # between two rows of three
    strip = (r0[:, None] + quads[None]).reshape(-1, 3)
    last = 3 * (cfg.rows - 1)
    strip = np.concatenate([strip, [[last, last + 1, per - 1], [last + 1, last + 2, per - 1]]])
    upper = (per * np.arange(m)[:, None, None] + strip[None]).reshape(-1, 3)
    upper = _facing(points, upper, normal, 1.0)
    upper_normals = _normals(points, upper, normal)

    # The underside: every row's two sides and the tip, flat between the sides, facing the head. The upper
    # side arches over it, so a lock is closed: seen from below it shows hair, not the back of its upper side.
    pick = np.r_[np.stack([3 * np.arange(cfg.rows), 3 * np.arange(cfg.rows) + 2], 1).reshape(-1), per - 1]
    under_of = (per * np.arange(m)[:, None] + pick[None]).reshape(-1)
    middle_of = (
        per * np.arange(m)[:, None] + np.r_[np.repeat(3 * np.arange(cfg.rows) + 1, 2), per - 1]
    ).reshape(-1)
    height = (move * normal).sum(1)
    sunk = np.maximum(
        height[under_of] - height[middle_of] + 0.2, 0.0
    )  # under the middle, where that is lower
    below = points[under_of] - sunk[:, None] * normal[under_of]
    k = len(pick)
    pairs_under = (len(pick) - 1) // 2
    r0 = 2 * np.arange(pairs_under - 1)[:, None]
    strip = (r0[:, None] + np.array([[0, 1, 3], [0, 3, 2]])[None]).reshape(-1, 3)
    strip = np.concatenate([strip, [[k - 3, k - 2, k - 1]]])
    under = (k * np.arange(m)[:, None, None] + strip[None]).reshape(-1, 3)
    under = _facing(below, under, normal[under_of], -1.0)
    under_normals = _normals(below, under, -normal[under_of])

    split = vertices_mm[source]
    skin = np.ones(len(split), bool)
    skin[np.unique(faces[haired[flame_faces].any(1)])] = False
    front = split[skin, 2].max() - 1.0  # the nose tip stays the front-most point of the head
    points[:, 2], below[:, 2] = np.minimum(points[:, 2], front), np.minimum(below[:, 2], front)
    n = len(split)
    number = np.repeat(np.arange(m), per).astype(float)
    drawn = np.stack([rise, np.tile(across, m), np.tile(u, m), number], 1)
    return Locks(
        np.concatenate([split, points, below]),
        np.concatenate([normals[source], upper_normals, under_normals]),
        np.concatenate([mesh.uv, uv, uv[under_of]]),
        np.concatenate([faces, upper + n, under + n + len(points)]),
        cfg,
        uv[upper],
        drawn[upper],
        mm_per_uv,
    )


def _facing(points: np.ndarray, faces: np.ndarray, normal: np.ndarray, sign: float) -> np.ndarray:
    """``faces`` turned so that each one's front looks along ``sign`` times the head's normal at it."""
    corners = points[faces]
    front = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    wrong = (front * normal[faces[:, 0]]).sum(1) * sign < 0
    return np.where(wrong[:, None], faces[:, ::-1], faces)


def _normals(points: np.ndarray, faces: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Unit vertex normals; a vertex whose faces are squeezed to nothing takes ``fallback``."""
    normals = np.asarray(trimesh.Trimesh(points, faces, process=False).vertex_normals)
    return np.where(np.linalg.norm(normals, axis=1, keepdims=True) < 0.5, fallback, normals)


def _drawn(corners: torch.Tensor, values: torch.Tensor, size: int, most: int = 3_000_000) -> torch.Tensor:
    """Triangles drawn into an image: (size * size, C) the ``values`` (D, 3, C) of the triangle with the
    highest first value over each texel, and -1 in the first value where there is none. ``corners``
    (D, 3, 2) are in texel centers (x right, y down)."""
    dev = corners.device
    out = torch.zeros(size * size, values.shape[2], device=dev)
    best = torch.full((size * size,), -1.0, device=dev)
    lo = corners.min(1).values.floor().long().clamp(0, size - 1)
    hi = corners.max(1).values.ceil().long().clamp(0, size - 1)
    span = hi - lo + 1
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    area = span[:, 0] * span[:, 1]
    fine = torch.nonzero((den.abs() > 1e-9) & (area < size * size // 64))[
        :, 0
    ]  # not a face torn over the map
    ends = torch.cumsum(area[fine], 0)
    start = 0
    while start < len(fine):
        base = int(ends[start - 1]) if start else 0
        stop = int(torch.searchsorted(ends, base + most)) + 1
        ids = fine[start:stop]
        start = stop
        f = torch.repeat_interleave(ids, area[ids])
        first = torch.cumsum(area[ids], 0) - area[ids]
        off = torch.arange(len(f), device=dev) - torch.repeat_interleave(first, area[ids])
        x = lo[f, 0] + off % span[f, 0]
        y = lo[f, 1] + off // span[f, 0]
        w0 = ((b[f, 1] - c[f, 1]) * (x - c[f, 0]) + (c[f, 0] - b[f, 0]) * (y - c[f, 1])) / den[f]
        w1 = ((c[f, 1] - a[f, 1]) * (x - c[f, 0]) + (a[f, 0] - c[f, 0]) * (y - c[f, 1])) / den[f]
        w = torch.stack([w0, w1, 1 - w0 - w1], 1)
        inside = w.min(1).values >= -1e-4
        f, w, texel = f[inside], w[inside], (y * size + x)[inside]
        here = (w[..., None] * values[f]).sum(1)
        best = best.scatter_reduce(0, texel, here[:, 0], "amax")
        top = here[:, 0] >= best[texel]
        out[texel[top]] = here[top]
    out[:, 0] = torch.where(best < 0, -1.0, out[:, 0])
    return out


def lock_shade(
    locks: Locks, texels: TexelMap, hair: torch.Tensor, tone: torch.Tensor | None = None
) -> torch.Tensor:
    """(T,) the factor on each texel's color that the layers give it. ``hair`` (T,) is how much each texel
    is hair in the texture: skin keeps its color. ``tone`` (T,) is the texels' brightness: light hair is
    shaded less, since every shade shows on it."""
    cfg, size, dev = locks.cfg, texels.size, hair.device
    index = torch.as_tensor(np.asarray(texels.index), dtype=torch.long, device=dev)
    corners = torch.as_tensor(locks.drawn_uv, dtype=torch.float32, device=dev)
    corners = corners * torch.tensor([size, -size], device=dev) + torch.tensor([-0.5, size - 0.5], device=dev)
    values = torch.as_tensor(locks.drawn, dtype=torch.float32, device=dev)
    values = torch.cat([values[..., :1].clamp_min(0), values[..., 1:]], -1)
    level, across, along, number = _drawn(corners, values, size)[index].T
    side = 1 - cfg.side_shade * (across.clamp(0, 1) ** 3 + 0.4 * (-across).clamp(0, 1) ** 3)
    streak = 0.6 * torch.sin(7.0 * across + 12.9898 * number) + 0.4 * torch.sin(
        17.0 * across + 78.233 * number
    )
    under = ((cfg.top_level - level) / cfg.top_level).clamp(0, 1)
    shade = (
        side * (1 + cfg.streak * streak) * (1 + cfg.tip_light * (along - 0.6)) * (1 - cfg.under_shade * under)
    )
    # Toward the hairline the shade fades out: the hair's first row is lit like the hair around it. The bare
    # scalp's shade fades out over a longer way: thin hair at the hairline is no dark band.
    image = torch.ones(size * size, device=dev)
    image[index] = hair.clamp(0, 1)
    image = image.view(1, size, size)
    reach = min(max(1, round(cfg.edge_mm / (locks.mm_per_uv / size))), size // 16) / 2

    def inside(sigma: float) -> torch.Tensor:
        return ((_blur(image, sigma).view(-1)[index] - 0.5) / 0.4).clamp(0, 1)

    bare = level < 0
    shade = torch.where(bare, torch.full_like(shade, cfg.gap_shade), shade)
    strength = hair.clamp(0, 1) * torch.where(bare, inside(2.5 * reach), inside(reach))
    if tone is not None and bool((hair > 0.5).any()):
        light = float(tone[hair > 0.5].median())
        strength = strength * float(
            np.clip(1.0 - (1 - cfg.light_hair) * (light - 0.15) / 0.3, cfg.light_hair, 1.0)
        )
    return 1 + strength * (shade - 1)
