"""Hair as layers of locks laid on the head: the head itself never moves.

``hair.grow_hair`` gives the hair's outer surface, as far as the photos show hair. Here that volume is filled
with locks: strips that start low in the hair and rise to its surface, each lying over the roots of the
locks below it, as roof shingles do. A lock tapers to a tip, is rounded across, and has its own length,
width, sideways curl and height, so the surface has steps and the outline is uneven.

The layout lives on a flat map of the scalp (as ``strands``: a point's distance from the map's middle is its
distance from the crown over the head, its angle is its direction from the crown). Hair runs outward from
the crown, turned by a whorl near it. Locks stand in rings around the crown; a ring's locks are longer than
the rings are apart, so three or four layers lie over any spot.

- Geometry (``hair_locks``): every lock vertex is a point of the map, lifted off the fitted head toward the
  hair's outer surface. Its texture coordinate is the scalp's under it, so a lock shows the photo's own hair.
  Where a lock runs past the hairline its tip hangs over the skin, a step above it, and keeps the color of
  its last piece of hair. No lock vertex leaves the person's outline in any photo.
- Shading (``lock_shade``): the same layout, read per texel: lighter on top of the uppermost lock, darker
  toward a lock's sides, darker on the layers seen in the gaps between locks, darkest on the bare scalp.

The first vertices of the result are the template's split vertices at the fitted head, in order
(docs/ML_INTERFACE.md section 1). A head without hair gets no locks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.hair import _off_person_mm
from noseme_ml.texture.strands import CROWN
from noseme_ml.texture.texels import TexelMap


@dataclass(frozen=True)
class LockSettings:
    ring_mm: float = 16.0  # the rings of lock roots are this far apart, from the crown outward
    length_mm: float = 75.0  # a lock's length: more than four rings, so the layers overlap
    width_mm: float = 12.0  # a lock's width at its widest
    crown_locks: int = 9  # locks that fan out from the crown itself
    whorl: float = 1.2  # radians the hair turns around the crown, fading over whorl_mm
    whorl_mm: float = 30.0
    wave_mm: tuple[float, float] = (2.5, 32.0)  # a lock sways this far to each side, once over this length
    tip_lift: tuple[float, float] = (
        -0.05,
        0.3,
    )  # a tip lies this share of the depth under or over the surface
    rows: int = 8  # segments along a lock
    depth: float = 0.6  # a lock's root lies this share of the hair's thickness under its surface
    depth_mm: tuple[float, float] = (2.0, 12.0)  # and no less and no more than this
    min_lift_mm: float = 0.8  # no lock vertex is nearer to the head than about this
    thin_mm: float = 2.5  # hair the texture shows where no thickness was measured is this thick
    round_mm: float = 1.2  # a lock's middle stands this far above its sides
    step_share: float = 0.85  # at the hairline the hair is this share of the thickness next to it: a step
    overhang_mm: tuple[float, float] = (0.0, 4.0)  # how far a tip runs past the hairline
    min_length_mm: float = 12.0  # a lock cut shorter than this by the hairline is left out
    ceiling_mm: float = 1.0  # a lock vertex may land this far off the person in a photo, no further
    min_hair_mm: float = 0.5  # a vertex with less hair than this is skin
    # Baked shade: factors on the texture's color.
    gap_shade: float = 0.5  # the bare scalp between locks
    top_level: float = 0.8  # a lock this near the surface is a top one: not darkened
    under_shade: float = 0.45  # how much darker the deepest layer is than the top one
    side_shade: float = 0.25  # how much darker a lock's very side is than its middle
    tip_light: float = 0.08  # how much lighter a lock's tip is than its root


@dataclass(frozen=True)
class Locks:
    points: np.ndarray  # (N + M, 3) mm: the template's split vertices at the fitted head, then the locks
    normals: np.ndarray  # (N + M, 3)
    uv: np.ndarray  # (N + M, 2)
    faces: np.ndarray  # (F', 3)
    layout: _Layout
    map_xy: np.ndarray  # (N, 2) the split vertices on the scalp map
    zone: np.ndarray  # (N,) bool: split vertices the map is valid for

    @property
    def shell(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.points, self.normals, self.uv, self.faces


@dataclass(frozen=True)
class _Layout:
    """The locks of every ring, as tables (K rings, up to J locks each)."""

    cfg: LockSettings
    count: np.ndarray  # (K,) locks in the ring
    root: np.ndarray  # (K,) the ring's distance from the crown, mm
    phase: np.ndarray  # (K,) the ring's turn, in locks
    center: np.ndarray  # (K, J) each lock's angle, radians
    half: np.ndarray  # (K, J) half its width, radians
    length: np.ndarray  # (K, J) mm
    end: np.ndarray  # (K, J) the share of its length it runs to (the hairline cuts it); 0: no lock
    curl: np.ndarray  # (K, J) radians its tip lies to the side
    level: np.ndarray  # (K, J) higher or lower than its ring, in levels (1: the whole depth)
    wave: np.ndarray  # (K, J) where in its sway the lock starts, radians
    lift: np.ndarray  # (K, J) how far its tip stands off the surface, in levels


def _layout(reach_mm: float, cfg: LockSettings, seed: int = 0) -> _Layout:
    rng = np.random.default_rng(seed)
    rings = max(1, int(np.ceil(reach_mm / cfg.ring_mm)))
    root = np.arange(rings) * cfg.ring_mm
    count = np.maximum(
        cfg.crown_locks, np.round(2 * np.pi * (root + 0.4 * cfg.length_mm) / cfg.width_mm)
    ).astype(int)
    count[0] = cfg.crown_locks
    most = int(count.max())
    sector = 2 * np.pi / count[:, None]
    fill = rng.uniform(0.78, 1.0, (rings, most))  # the share of its sector a lock fills
    shift = rng.uniform(-1, 1, (rings, most)) * (1 - fill) / 2
    phase = rng.uniform(0, 1, rings)
    center = (np.arange(most)[None] + 0.5 + phase[:, None] + shift) * sector
    length = cfg.length_mm * rng.uniform(0.7, 1.3, (rings, most))
    curl = rng.uniform(-0.3, 0.3, (rings, most)) * sector
    level = rng.uniform(-0.08, 0.08, (rings, most))
    wave = rng.uniform(0, 2 * np.pi, (rings, most))
    lift = rng.uniform(*cfg.tip_lift, (rings, most))
    end = np.where(np.arange(most)[None] < count[:, None], 1.0, 0.0)
    return _Layout(cfg, count, root, phase, center, fill * sector / 2, length, end, curl, level, wave, lift)


def _width(u):
    """A lock's width (1 at its widest) at share ``u`` of its length: narrower at the root, a tip at 1."""
    return (1 - u**3) ** 0.75 * (0.75 + 0.25 * (u / 0.3).clip(0, 1))


def _lib(x):
    return np if isinstance(x, np.ndarray) else torch


def _turn(r, cfg: LockSettings):
    """Radians the hair at distance ``r`` from the crown is turned around it (the whorl)."""
    return cfg.whorl * _lib(r).exp(-r / cfg.whorl_mm)


def _sway(along, length, far, curl, wave, cfg: LockSettings):
    """Radians a lock's middle line lies to the side of its root's direction, ``along`` (share of its
    length) from the root and ``far`` mm from the crown: its curl toward the tip, and its sway."""
    reach, period = cfg.wave_mm
    sway = _lib(along).sin(2 * np.pi * along * length / period + wave) - _lib(along).sin(wave)
    return curl * along**2 + reach / (far.clip(15.0, None)) * sway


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


def hair_locks(
    mesh: UVMesh,
    vertices_mm: np.ndarray,
    grown_mm: np.ndarray,
    thickness_mm: np.ndarray,
    scalp: np.ndarray,
    hair_image: np.ndarray | None = None,
    views: list[tuple[np.ndarray, object]] | None = None,
    settings: LockSettings | None = None,
) -> Locks | None:
    """The head with its hair as locks, or ``None`` for a head without hair. ``vertices_mm`` (V, 3) is the
    fitted head, ``grown_mm`` (V, 3) the hair's outer surface on it (``hair.grow_hair``), ``thickness_mm``
    (V,) the hair's thickness, ``scalp`` (V,) where hair can be, ``hair_image`` (S, S) how much the texture
    is hair (rows as in the PNG; without it, the vertices with hair say), ``views`` the photos as (classes,
    camera)."""
    cfg = settings or LockSettings()
    haired = thickness_mm > cfg.min_hair_mm
    if not haired.any():
        return None
    source, faces = np.asarray(mesh.source), np.asarray(mesh.faces)
    flame_faces = source[faces]
    n_flame = len(vertices_mm)
    normals = np.asarray(trimesh.Trimesh(vertices_mm, flame_faces, process=False).vertex_normals)

    # The map is valid on the scalp and one ring of triangles around it, where the tips hang.
    pairs = np.concatenate([flame_faces[:, [0, 1]], flame_faces[:, [1, 2]], flame_faces[:, [2, 0]]])
    links = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_flame, n_flame))
    links = ((links + links.T) > 0).astype(float).tocsr()
    zone = scalp | (links @ scalp.astype(float) > 0)
    center = vertices_mm[scalp].mean(0)
    radius = float(np.linalg.norm(vertices_mm[scalp] - center, axis=1).mean())
    xy = scalp_map(vertices_mm, center, radius)[source]
    tri = xy[faces]
    ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    usable = zone[flame_faces].all(1)
    usable &= area * np.sign(np.median(area[usable])) > 1e-6  # the map folds under the ears: not there
    find = _Finder(xy, faces[usable])

    # At the hairline the thickness fades to nothing. The locks keep most of the thickness next to them,
    # so the hair ends in a step over the skin.
    spread = links.multiply(thickness_mm[None, :]).max(axis=1).toarray()[:, 0]
    lift = np.maximum(np.maximum(thickness_mm, cfg.step_share * spread), cfg.thin_mm)
    out = grown_mm - vertices_mm
    fields = np.concatenate(
        [vertices_mm, normals, out, lift[:, None], haired[:, None].astype(float)], axis=1
    )[source]

    def on_head(at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        face, weights, inside = find(at)
        corners = find.faces[face]
        uv = (weights[..., None] * mesh.uv[corners]).sum(1)
        return (weights[..., None] * fields[corners]).sum(1), uv, inside, face

    def on_map(far: np.ndarray, angle: np.ndarray) -> np.ndarray:
        angle = angle + _turn(far, cfg)
        return np.stack([far * np.cos(angle), far * np.sin(angle)], -1)

    reach = float(np.linalg.norm(xy[haired[source]], axis=1).max())
    lay = _layout(reach, cfg)
    ring, lock = np.nonzero(lay.end > 0)
    root, center_at, half = lay.root[ring], lay.center[ring, lock], lay.half[ring, lock]
    length, curl, wave = lay.length[ring, lock], lay.curl[ring, lock], lay.wave[ring, lock]

    # Where the hairline cuts each lock: walk its middle line from the root while there is hair.
    walk = np.linspace(0.0, 1.0, 25)
    far = root[:, None] + walk * length[:, None]
    line = on_map(
        far, center_at[:, None] + _sway(walk[None], length[:, None], far, curl[:, None], wave[:, None], cfg)
    )
    got, uv, inside, _ = on_head(line.reshape(-1, 2))
    is_hair = (got[:, 10] > 0.5) & inside
    if hair_image is not None:  # the texture's own hairline: a lock's color is the texture under it
        is_hair = inside & _on_image(hair_image, uv)
    run = np.cumprod(is_hair.reshape(len(ring), -1), axis=1).sum(1)  # samples of hair from the root
    hair_end = walk[np.maximum(run - 1, 0)]
    rng = np.random.default_rng(1)
    over = rng.uniform(*cfg.overhang_mm, len(ring)) / length
    end = np.where(run == len(walk), 1.0, np.minimum(hair_end + over, 1.0))
    keep = (run >= 2) & (end * length >= cfg.min_length_mm)
    ends = np.zeros_like(lay.end)
    ends[ring[keep], lock[keep]] = end[keep]
    lay = replace(lay, end=ends)
    if not keep.any():
        return None
    ring, root, center_at, half = ring[keep], root[keep], center_at[keep], half[keep]
    length, curl, end, hair_end, wave = length[keep], curl[keep], end[keep], hair_end[keep], wave[keep]
    level, tip = lay.level[ring, lock[keep]], lay.lift[ring, lock[keep]]

    # The vertices: ``rows`` rows of three (side, middle, side), then the tip.
    m = len(ring)
    steps = (np.arange(cfg.rows) / (cfg.rows - 0.4)) ** 0.9  # the rows lie closer toward the tip: a round end
    u = np.r_[np.repeat(steps, 3), 1.0]  # (P,) share of the lock's own length
    across = np.r_[np.tile([-1.0, 0.0, 1.0], cfg.rows), 0.0]
    along = u[None] * end[:, None]  # (m, P) share of the full length
    far = root[:, None] + along * length[:, None]
    sway = _sway(along, length[:, None], far, curl[:, None], wave[:, None], cfg)
    angle = center_at[:, None] + sway + across[None] * (half[:, None] * _width(u)[None])
    at = on_map(far, angle)
    got, _, _, _ = on_head(at.reshape(-1, 2))
    foot, normal, toward, high = got[:, :3], got[:, 3:6], got[:, 6:9], got[:, 9]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    # Texture: the scalp's under the vertex, but never past the lock's last hair, and on the lock's own side
    # of the head's middle line (the template's UV map is cut there, and both sides hold the same hair).
    held = np.minimum(along, np.maximum(hair_end - 3.0 / length, 0.0)[:, None])
    uv_at = on_map(root[:, None] + held * length[:, None], angle)
    uv_at = uv_at.reshape(-1, 2)
    middle = on_map(root + 0.5 * end * length, center_at)
    own = np.repeat(on_head(middle)[1][:, 0], len(u))  # where on the UV map each lock reads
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

    # Height: a lock rises from under the layers above it to the hair's surface.
    rise = (
        _rise(along * length[:, None] / cfg.length_mm, ring[:, None] == 0)
        + level[:, None]
        + tip[:, None] * u[None] ** 2
    )
    depth = np.clip(cfg.depth * high, *cfg.depth_mm)
    size = np.linalg.norm(toward, axis=1)
    toward = toward + normal * np.maximum(high - size, 0.0)[:, None]  # the step at the hairline
    size = np.maximum(np.linalg.norm(toward, axis=1), 1e-6)
    share = np.clip(1 - depth * (1 - rise.reshape(-1)) / size, 0.0, 1.1)
    rounded = cfg.round_mm * (np.tile(_width(u) * (1 - 1.6 * np.abs(across)), m))
    move = toward * share[:, None] + normal * rounded[:, None]
    if views:  # the photos' outlines are a ceiling for every vertex
        shares = np.linspace(1.0, 0.0, 11)
        tries = foot[:, None] + shares[None, :, None] * move[:, None]
        allowed = np.ones(tries.shape[:2], bool)
        for classes, cam in views:
            allowed &= _off_person_mm(classes, cam, tries) <= cfg.ceiling_mm
        allowed[:, -1] = True
        move = move * shares[np.argmax(allowed, axis=1)][:, None]
    # Never on the head itself, and where the ceiling presses the layers flat they still lie in their order.
    floor = cfg.min_lift_mm * (0.5 + rise.reshape(-1).clip(0, 1.3))
    low = (move * normal).sum(1) < floor
    move[low] += normal[low] * (floor[low] - (move[low] * normal[low]).sum(1))[:, None]
    points = foot + move

    per = len(u)
    r0 = 3 * np.arange(cfg.rows - 1)[:, None]
    quads = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])  # between two rows of three
    strip = (r0[:, None] + quads[None]).reshape(-1, 3)
    last = 3 * (cfg.rows - 1)
    strip = np.concatenate([strip, [[last, last + 1, per - 1], [last + 1, last + 2, per - 1]]])
    lock_faces = (per * np.arange(m)[:, None, None] + strip[None]).reshape(-1, 3)
    # The front of every face looks away from the head.
    corners = points[lock_faces]
    facing = (
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * normal[lock_faces[:, 0]]
    ).sum(1)
    lock_faces = np.where(facing[:, None] < 0, lock_faces[:, ::-1], lock_faces)
    lock_normals = np.asarray(trimesh.Trimesh(points, lock_faces, process=False).vertex_normals)
    flat = np.linalg.norm(lock_normals, axis=1) < 0.5  # a lock squeezed to nothing has no side to face
    lock_normals = np.where(flat[:, None], normal, lock_normals)

    split = vertices_mm[source]
    skin = np.ones(len(split), bool)
    skin[np.unique(faces[haired[flame_faces].any(1)])] = False
    front = split[skin, 2].max() - 1.0  # the nose tip stays the front-most point of the head
    points[:, 2] = np.minimum(points[:, 2], front)
    n = len(split)
    return Locks(
        np.concatenate([split, points]),
        np.concatenate([normals[source], lock_normals]),
        np.concatenate([mesh.uv, uv]),
        np.concatenate([faces, lock_faces + n]),
        lay,
        xy,
        zone[source],
    )


def _on_image(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """(P,) bool: whether the texture at ``uv`` (P, 2) is hair, by ``image`` (S, S), rows as in the PNG."""
    size = len(image)
    col = np.clip((uv[:, 0] * size).astype(int), 0, size - 1)
    row = np.clip(((1 - uv[:, 1]) * size).astype(int), 0, size - 1)
    return image[row, col] > 0.5


def _rise(along, crown):
    """A lock's level (0: deepest, 1: on the hair's surface) at ``along``, its distance from the root in
    full lock lengths. The crown's own locks lie on the surface: nothing covers them."""
    level = along.clip(0, 1) ** 0.7
    if isinstance(level, np.ndarray):
        return np.where(crown, np.maximum(level, 0.85), level)
    return torch.where(crown, level.clamp_min(0.85), level)


def lock_shade(locks: Locks, texels: TexelMap, hair: torch.Tensor) -> torch.Tensor:
    """(T,) the factor on each texel's color that the layers give it. ``hair`` (T,) is how much each texel
    is hair in the texture: skin keeps its color."""
    device = hair.device
    lay, cfg = locks.layout, locks.layout.cfg
    corners = torch.as_tensor(np.asarray(texels.corners), dtype=torch.long, device=device)
    bary = torch.as_tensor(np.asarray(texels.bary), dtype=torch.float32, device=device)
    shade = torch.ones(len(corners), device=device)
    zone = torch.as_tensor(locks.zone, device=device)
    ids = torch.nonzero(zone[corners].all(1))[:, 0]
    if len(ids) == 0:
        return shade
    corners, bary = corners[ids], bary[ids]

    def on(values: np.ndarray) -> torch.Tensor:
        values = torch.as_tensor(values, dtype=torch.float32, device=device).reshape(len(locks.zone), -1)
        return (bary[..., None] * values[corners]).sum(1)

    xy, hair = on(locks.map_xy), hair[ids].clamp(0, 1)
    far = xy.norm(dim=1)
    angle = torch.atan2(xy[:, 1], xy[:, 0]) - _turn(far, cfg)
    table = {
        name: torch.as_tensor(getattr(lay, name), dtype=torch.float32, device=device)
        for name in ("center", "half", "length", "end", "curl", "level", "wave", "lift")
    }
    best = torch.full_like(far, -1.0)  # the level of the uppermost lock over the texel
    tone = torch.zeros_like(far)
    two_pi = 2 * torch.pi
    for k in range(len(lay.root)):
        count = int(lay.count[k])
        sector = two_pi / count
        j = (torch.floor(torch.remainder(angle, two_pi) / sector - float(lay.phase[k])).long()) % count
        length, end = table["length"][k, j], table["end"][k, j]
        along = (far - float(lay.root[k])) / length
        u = along / end.clamp_min(1e-6)
        inside = (along >= 0) & (u <= 1) & (end > 0)
        u = u.clamp(0, 1)
        sway = _sway(along.clamp(0, 1), length, far, table["curl"][k, j], table["wave"][k, j], cfg)
        off = torch.remainder(angle - table["center"][k, j] - sway + torch.pi, two_pi)
        t = (off - torch.pi).abs() / (table["half"][k, j] * _width(u)).clamp_min(1e-6)
        inside &= t <= 1
        crown = torch.full_like(inside, k == 0)
        level = (
            _rise(along * length / cfg.length_mm, crown) + table["level"][k, j] + table["lift"][k, j] * u**2
        )
        here = (1 - cfg.side_shade * t.clamp(0, 1) ** 3) * (1 + cfg.tip_light * (u - 0.6))
        top = inside & (level > best)
        best = torch.where(top, level, best)
        tone = torch.where(top, here, tone)
    under = ((cfg.top_level - best) / cfg.top_level).clamp(0, 1)
    covered = tone * (1 - cfg.under_shade * under)
    shade[ids] = 1 + hair * (torch.where(best >= 0, covered, torch.full_like(covered, cfg.gap_shade)) - 1)
    return shade
