"""Bake the head's texture from the photos: project, weigh, match colors, blend, fill.

Every covered texel is a point on the fitted head. For each photo it is projected through that photo's
fitted camera and its color is read where it lands (bilinear). Its weight is how squarely the surface faces
the camera (cos^2, nothing below ``min_facing``). The weight is zero where the head itself hides the point
(a depth buffer of the texel points), near the head's outline, and where the segmenter says the pixel is
background or clothes. The photos' exposures are matched to the front one on the texels both see well.

Blending has two bands, so the photos do not smear into each other. The smooth colors (a few mm and up) are
the weighted mean of all photos: no seam. The fine detail comes from the photo that sees the texel best:
no double images. Around the eyes the detail comes from the front photo alone when it sees them.

Everything nobody saw (back and top of the head, under the chin, the gaps between UV islands) is filled
outward from the seen part by push-pull, hair from hair and skin from skin. The scalp is hair when the photos
show hair on it, so the top of the head is not bald. Detail from random well-seen hair squares is quilted
over the filled hair, so it is not a blur.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from noseme_ml.texture.segment import BACKGROUND, CLOTHES, HAIR
from noseme_ml.texture.texels import TexelMap


@dataclass(frozen=True)
class BakeSettings:
    min_facing: float = 0.25  # cosine between surface normal and view ray below which a photo is not used
    depth_cell_px: int = 4  # depth-buffer cell size in photo pixels
    depth_tolerance_mm: float = 3.0  # a point this far behind the nearest one in its cell is still visible
    outline_cells: int = 3  # cells along the head's outline in the photo that are not used (12 px)
    full_weight: float = 0.3  # summed weight at which a texel is fully photo; below it, mixed with the fill
    gain_limits: tuple[float, float] = (0.7, 1.4)  # per-channel exposure correction of a photo
    match_weight: float = 0.3  # both photos must weigh at least this on a texel to compare its colors
    smooth_texels: int = 16  # the two bands split at this size (16 texels of 2048: about 3 mm on the face)
    detail_power: float = 8.0  # the detail band takes the photos' weights to this power: the best one wins
    has_hair: float = 0.3  # share of the seen scalp that must be hair to fill the unseen scalp with hair
    swatch_texels: int = 64  # side of the hair squares whose detail is quilted into the filled hair


class TextureBaker:
    """Add the photos one by one (``add``), the front one first; then ``finish`` gives the texture."""

    def __init__(
        self,
        texels: TexelMap,
        points_mm: np.ndarray,
        normals: np.ndarray,
        device: str | torch.device = "cpu",
        settings: BakeSettings | None = None,
        regions: dict[str, np.ndarray] | None = None,
    ):
        """``points_mm``, ``normals`` and the ``regions`` masks (``scalp``, ``eyes``: 1 inside) are per split
        vertex, in the frame the cameras use. A texel is in a region when its triangle mostly is."""
        self.texels, self.dev, self.cfg = texels, torch.device(device), settings or BakeSettings()
        on = lambda a: torch.as_tensor(texels.on_surface(a), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.points = on(points_mm)  # (T, 3)
        self.normals = F.normalize(on(normals), dim=1)
        self.regions = {k: on(np.asarray(v, float)[:, None])[:, 0] > 0.5 for k, v in (regions or {}).items()}
        self.colors: list[torch.Tensor] = []  # (T, 3) in 0..1, per photo
        self.weights: list[torch.Tensor] = []  # (T,)
        self.hair: list[torch.Tensor] = []  # (T,) 1 where the photo shows hair

    def add(
        self,
        rgb: np.ndarray,
        rotation: np.ndarray,
        translation: np.ndarray,
        focal_px: float,
        center_px: tuple[float, float],
        classes: np.ndarray | None = None,
    ) -> float:
        """Project the texels into one photo (H, W, 3 uint8), with its segmenter classes (H, W) if known.
        Returns the share of texels it sees."""
        cfg, dev = self.cfg, self.dev
        rot = torch.as_tensor(rotation, dtype=torch.float32, device=dev)
        cam = self.points @ rot.T + torch.as_tensor(translation, dtype=torch.float32, device=dev)
        z = cam[:, 2].clamp_min(1e-3)
        u = cam[:, 0] / z * focal_px + center_px[0]
        v = cam[:, 1] / z * focal_px + center_px[1]
        h, w = rgb.shape[:2]
        facing = (self.normals @ rot.T * -F.normalize(cam, dim=1)).sum(1)
        usable = (facing > cfg.min_facing) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        usable &= self._visible(u, v, cam[:, 2], usable, w, h)
        hair = torch.zeros_like(u)
        if classes is not None:
            label = torch.as_tensor(classes, device=dev)[v.long().clamp(0, h - 1), u.long().clamp(0, w - 1)]
            usable &= (label != BACKGROUND) & (label != CLOTHES)
            hair = (label == HAIR).float()

        photo = torch.from_numpy(np.require(rgb, requirements="W")).to(dev)  # PIL arrays are read-only
        image = photo.permute(2, 0, 1)[None].float() / 255
        grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], 1)[None, :, None]  # pixel edges at -1 and 1
        color = F.grid_sample(image, grid, mode="bilinear", align_corners=False)[0, :, :, 0].T
        self.colors.append(color)
        self.weights.append(torch.where(usable, facing.clamp_min(0) ** 2, 0.0))
        self.hair.append(hair)
        return float(usable.float().mean())

    def _visible(self, u, v, depth, usable, w, h) -> torch.Tensor:
        """Not hidden by a nearer part of the head (the nearest depth in the 3 x 3 cells around), and not on
        the head's outline in the photo, where a small fit error would read the background instead."""
        cfg = self.cfg
        cs = cfg.depth_cell_px
        cw, ch = w // cs + 1, h // cs + 1
        cell = (v.clamp(0, h - 1) // cs).long() * cw + (u.clamp(0, w - 1) // cs).long()
        far = torch.full((ch * cw,), float("inf"), device=self.dev)
        nearest = far.scatter_reduce(0, cell[usable], depth[usable], "amin").view(1, 1, ch, cw)
        inside = torch.isfinite(nearest).float()  # cells the head covers
        k = 2 * cfg.outline_cells + 1
        inside = -F.max_pool2d(-inside, k, stride=1, padding=cfg.outline_cells)  # shrink by the margin
        nearest = -F.max_pool2d(-nearest, 3, stride=1, padding=1)
        return (depth <= nearest.view(-1)[cell] + cfg.depth_tolerance_mm) & (inside.view(-1)[cell] > 0)

    def finish(self) -> np.ndarray:
        """The (size, size, 3) uint8 texture."""
        cfg = self.cfg
        colors = torch.stack(self.colors)  # (V, T, 3); the first photo is the front one
        weights = torch.stack(self.weights)  # (V, T)
        for i in range(1, len(colors)):  # match each photo's exposure to the first on what both see well
            both = (weights[0] > cfg.match_weight) & (weights[i] > cfg.match_weight)
            if both.sum() > 1000:
                ratio = colors[0][both].median(0).values / colors[i][both].median(0).values.clamp_min(1e-3)
                colors[i] = (colors[i] * ratio.clamp(*cfg.gain_limits)).clamp(0, 1)
        detail = weights.clone()
        if "eyes" in self.regions:  # the eyes' detail from the front photo alone, where it sees them
            detail[1:, self.regions["eyes"] & (weights[0] > 0)] = 0
        total = weights.sum(0)
        hair = (weights * torch.stack(self.hair)).sum(0) / total.clamp_min(1e-8)

        size, n = self.texels.size, len(colors)
        index = torch.as_tensor(self.texels.index, dtype=torch.long, device=self.dev)

        def image(values: torch.Tensor) -> torch.Tensor:  # (T, C) texel values -> (C, size, size)
            out = torch.zeros(values.shape[1], size * size, device=self.dev)
            out[:, index] = values.T
            return out.view(-1, size, size)

        color = self._two_bands(
            [image(colors[i]) for i in range(n)],
            [image(weights[i, :, None]) for i in range(n)],
            [image(detail[i, :, None]) for i in range(n)],
        )
        seen = image((total / cfg.full_weight).clamp(0, 1)[:, None])
        hair_seen = image(hair[:, None])
        is_hair = (hair_seen > 0.5).float()
        skin_fill = push_pull(color, seen * (1 - is_hair))
        hair_fill = push_pull(color, seen * is_hair)
        hair_where = push_pull(hair_seen, seen)  # how hairy the unseen parts are, from the seen ones around
        if "scalp" in self.regions:
            scalp = image(self.regions["scalp"].float()[:, None])
            seen_scalp = (seen * scalp).sum()
            if seen_scalp > 0 and (seen * scalp * is_hair).sum() / seen_scalp > cfg.has_hair:
                hair_where = torch.maximum(hair_where, scalp)
        hair_fill = hair_fill + self._detail_quilt(color, seen * is_hair)  # hair, not a smooth blur
        fill = hair_where * hair_fill + (1 - hair_where) * skin_fill
        out = seen * color + (1 - seen) * fill
        return (out.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()

    def _two_bands(self, colors: list, weights: list, detail_weights: list) -> torch.Tensor:
        """Smooth band: the weighted mean of every photo. Detail band: the photo that sees the texel best
        (its detail weight to a high power)."""
        k = self.cfg.smooth_texels
        smooth_sum = torch.zeros_like(colors[0])
        detail_sum = torch.zeros_like(colors[0])
        weight_sum, power_sum = torch.zeros_like(weights[0]), torch.zeros_like(weights[0])
        for color, weight, detail in zip(colors, weights, detail_weights, strict=True):
            seen = (weight > 0).float()
            low = F.avg_pool2d((color * seen)[None], k)[0] / F.avg_pool2d(seen[None], k)[0].clamp_min(1e-6)
            low = F.interpolate(low[None], size=color.shape[-2:], mode="bilinear", align_corners=False)[0]
            power = detail**self.cfg.detail_power
            smooth_sum += weight * low
            detail_sum += power * (color - low)
            weight_sum += weight
            power_sum += power
        return smooth_sum / weight_sum.clamp_min(1e-8) + detail_sum / power_sum.clamp_min(1e-30)

    def _detail_quilt(self, color: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Fine detail for a filled part. The map is covered with overlapping squares, each the detail of a
        random well-seen square of ``color`` (``weight`` near 1), blended with a soft window. Random sources
        and soft edges: no pattern repeats and no seam shows. The colors stay those of the fill."""
        size = color.shape[-1]
        k = min(self.cfg.swatch_texels, size // 4)
        if k < 16:  # a map too small to hold a square with detail in it
            return torch.zeros_like(color)
        score = F.avg_pool2d(weight[None], k, stride=k // 4)[0, 0]
        good = torch.nonzero(score > 0.8)  # top-left corners of well-seen squares, in k/4 steps
        if len(good) == 0:
            return torch.zeros_like(color)
        smooth = F.interpolate(F.avg_pool2d(color[None], 16), size=(size, size), mode="bilinear")[0]
        detail = color - smooth
        step = k // 2
        n = (size - k) // step + 2  # squares per side, so they cover the map
        pick = good[torch.randint(len(good), (n * n,), generator=torch.Generator().manual_seed(0))].to(
            self.dev
        )
        offsets = torch.arange(k, device=self.dev)
        rows = (pick[:, 0] * (k // 4))[:, None] + offsets  # (n*n, k)
        cols = (pick[:, 1] * (k // 4))[:, None] + offsets
        patches = detail[:, rows[:, :, None], cols[:, None, :]]  # (3, n*n, k, k)
        window = torch.hann_window(k + 2, periodic=False, device=self.dev)[1:-1]
        window = window[:, None] * window[None, :]
        cover = (n - 1) * step + k
        flat = (patches * window).permute(0, 2, 3, 1).reshape(1, 3 * k * k, n * n)
        summed = F.fold(flat, (cover, cover), k, stride=step)[0]
        weights = F.fold(window.reshape(1, k * k, 1).expand(1, k * k, n * n), (cover, cover), k, stride=step)[
            0
        ]
        return (summed / weights.clamp_min(1e-6))[:, :size, :size]


def push_pull(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Fill where ``alpha`` (1, H, W) is below 1 from coarser averages of the known part. H = W = 2^k.

    Down: halve the premultiplied color and the coverage until one pixel is left. Up: each level keeps what it
    knows and takes the rest from the level above, so a hole gets the smooth color of its surroundings.
    """
    levels = [(rgb * alpha, alpha)]
    while levels[-1][1].shape[-1] > 1:
        color, cover = levels[-1]
        color_sum, cover_sum = F.avg_pool2d(color[None], 2)[0] * 4, F.avg_pool2d(cover[None], 2)[0] * 4
        cover_new = cover_sum.clamp(max=1)
        levels.append((color_sum / cover_sum.clamp_min(1e-8) * cover_new, cover_new))
    out = levels[-1][0] / levels[-1][1].clamp_min(1e-8)
    for color, cover in reversed(levels[:-1]):
        up = F.interpolate(out[None], size=color.shape[-2:], mode="bilinear", align_corners=False)[0]
        out = color + (1 - cover) * up
    return out
