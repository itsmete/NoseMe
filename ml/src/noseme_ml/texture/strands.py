"""Hair strands for the part of the scalp no photo saw.

The scalp is unrolled around the crown into a flat map: a point's distance from the map's middle is its
distance from the crown over the head, its angle is its direction from the crown. On that map hair runs
outward from the crown: forward over the top, down the sides and the back. The direction is not straight. It
turns around the crown in a whorl, and it wanders by a slowly changing angle, so locks wave and cross.

A strand is noise smeared along that direction (a line integral convolution): for every texel, walk the
flow both ways and average a noise pattern along the walk. Three grains give three layers: single strands,
bundles of strands, and whole locks that are lighter or darker. Every value is a function of the point on
the head, so nothing repeats and no UV seam shows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

CROWN = (0.0, 0.85, -0.5)  # the crown's direction from the middle of the scalp (head frame: +Y up, +Z front)


@dataclass(frozen=True)
class StrandSettings:
    # (grain mm, half length mm) of the three layers: strands, bundles, locks.
    strand: tuple[float, float] = (0.35, 7.0)
    bundle: tuple[float, float] = (1.2, 20.0)
    lock: tuple[float, float] = (5.0, 45.0)
    wander: float = 0.45  # radians the direction wanders off the straight fall
    wander_mm: float = 28.0  # over this distance
    whorl: float = 1.1  # radians the hair turns right at the crown, fading over whorl_mm
    whorl_mm: float = 30.0
    shine: float = 0.15  # how much brighter the lightest strands are than the darkest are dark
    noise_cells: int = 1024  # side of the noise pattern; it tiles, far beyond what one walk covers


def strand_detail(
    points: torch.Tensor,
    center: torch.Tensor,
    texel_mm: float = 0.0,
    seed: int = 0,
    settings: StrandSettings | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``points`` (N, 3) mm on the head, ``center`` (3,) the middle of the scalp, ``texel_mm`` how far apart
    the points lie: a strand is never finer than 2.2 times that, or it would flicker between texels.
    Returns (fine, locks), each (N,) with mean 0 and spread 1: the strands and bundles, and the lighter and
    darker locks."""
    cfg = settings or StrandSettings()
    strand = (max(cfg.strand[0], 2.2 * texel_mm), cfg.strand[1])
    dev = points.device
    gen = torch.Generator().manual_seed(seed)
    patterns = torch.rand(4, cfg.noise_cells, cfg.noise_cells, generator=gen).to(dev) * 2 - 1
    patterns = F.pad(patterns[None], (1, 1, 1, 1), mode="circular")[0]  # a tile ends in its neighbor

    axis = F.normalize(torch.tensor(CROWN, device=dev), dim=0)
    e1 = torch.tensor([1.0, 0.0, 0.0], device=dev)
    e2 = torch.linalg.cross(axis, e1)
    off = points - center
    radius = off.norm(dim=1).mean()
    q = F.normalize(off, dim=1)
    from_crown = torch.acos((q @ axis).clamp(-1, 1)) * radius  # mm over the head
    turn = torch.atan2(q @ e2, q @ e1)
    start = torch.stack([from_crown * turn.cos(), from_crown * turn.sin()], 1)  # (N, 2) on the map, mm

    def noise(layer: int, at: torch.Tensor, grain: float) -> torch.Tensor:
        return _tiled(patterns[layer], at / grain)

    def flow(at: torch.Tensor) -> torch.Tensor:
        """(N, 2) unit direction of the hair at map positions: outward, turned by the whorl and the wander."""
        far = at.norm(dim=1).clamp_min(1e-3)
        angle = cfg.whorl * torch.exp(-far / cfg.whorl_mm) + cfg.wander * 2 * noise(3, at, cfg.wander_mm)
        out = at / far[:, None]
        cos, sin = angle.cos(), angle.sin()
        return torch.stack([cos * out[:, 0] - sin * out[:, 1], sin * out[:, 0] + cos * out[:, 1]], 1)

    def smeared(layer: int, grain: float, half_mm: float) -> torch.Tensor:
        steps = max(2, int(half_mm / grain + 0.5))
        step = half_mm / steps
        total = noise(layer, start, grain)
        for sign in (1.0, -1.0):
            at = start
            for i in range(1, steps + 1):
                at = at + sign * step * flow(at)
                total = total + (0.5 + 0.5 * torch.cos(torch.tensor(torch.pi * i / (steps + 1)))) * noise(
                    layer, at, grain
                )
        return (total - total.mean()) / total.std().clamp_min(1e-6)

    fine = 0.8 * smeared(0, *strand) + 0.6 * smeared(1, *cfg.bundle)
    fine = fine / fine.std().clamp_min(1e-6)
    fine = fine + cfg.shine * (fine**2 - 1)  # a few bright strands on darker hair
    return fine / fine.std().clamp_min(1e-6), smeared(2, *cfg.lock)


def _tiled(pattern: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """(N,) a noise pattern read at ``cells`` (N, 2), in its cells, between the cells' centers. The pattern
    (n + 2, n + 2) is a tile of n cells with one cell of its neighbors around it (circular padding), so it
    repeats every n cells with no seam: not on the map's lines x = 0 and y = 0 either."""
    n = pattern.shape[-1] - 2
    inside = cells - (cells / n).floor() * n  # 0..n along the tile
    grid = ((inside + 1) / (n + 2) * 2 - 1)[None, :, None]
    return F.grid_sample(pattern[None, None], grid, mode="bilinear", align_corners=False)[0, 0, :, 0]
