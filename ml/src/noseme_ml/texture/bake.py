"""Bake the head's texture from the photos: project, weigh, match colors, blend, fill.

Every covered texel is a point on the fitted head. For each photo it is projected through that photo's fitted
camera; its color is read where it lands (bilinear). The weight is how squarely the surface faces the camera
(cos^2, nothing below ``min_facing``), and zero where the head itself hides the point (a depth buffer of the
texel points). The photos' exposures are matched to the front one on the texels both see well. The weighted
mean of the photos is the texture where someone saw it. Everything else (back of the head, under the chin,
the gaps between UV islands) is filled outward from the seen part by push-pull, so it gets the person's own
skin and hair colors and no seam shows at the edge of a UV island.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from noseme_ml.texture.texels import TexelMap


@dataclass(frozen=True)
class BakeSettings:
    min_facing: float = 0.2  # cosine between surface normal and view ray below which a photo is not used
    depth_cell_px: int = 4  # depth-buffer cell size in photo pixels
    depth_tolerance_mm: float = 3.0  # a point this far behind the nearest one in its cell is still visible
    outline_cells: int = 3  # cells along the head's outline in the photo that are not used (12 px)
    full_weight: float = 0.3  # summed weight at which a texel is fully photo; below it, mixed with the fill
    gain_limits: tuple[float, float] = (0.7, 1.4)  # per-channel exposure correction of a photo
    match_weight: float = 0.3  # both photos must weigh at least this on a texel to compare its colors


class TextureBaker:
    """Add the photos one by one (``add``), then ``finish`` gives the (size, size, 3) uint8 texture."""

    def __init__(
        self,
        texels: TexelMap,
        points_mm: np.ndarray,
        normals: np.ndarray,
        device: str | torch.device = "cpu",
        settings: BakeSettings | None = None,
    ):
        """``points_mm`` and ``normals`` are per split vertex, in the frame the cameras use."""
        self.texels, self.dev, self.cfg = texels, torch.device(device), settings or BakeSettings()
        on = lambda a: torch.as_tensor(texels.on_surface(a), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.points = on(points_mm)  # (T, 3)
        self.normals = F.normalize(on(normals), dim=1)
        self.colors: list[torch.Tensor] = []  # (T, 3) in 0..1, per photo
        self.weights: list[torch.Tensor] = []  # (T,)

    def add(
        self,
        rgb: np.ndarray,
        rotation: np.ndarray,
        translation: np.ndarray,
        focal_px: float,
        center_px: tuple[float, float],
    ) -> float:
        """Project the texels into one photo (H, W, 3 uint8). Returns the share of texels it sees."""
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

        photo = torch.from_numpy(np.require(rgb, requirements="W")).to(dev)  # PIL arrays are read-only
        image = photo.permute(2, 0, 1)[None].float() / 255
        grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], 1)[None, :, None]  # pixel edges at -1 and 1
        color = F.grid_sample(image, grid, mode="bilinear", align_corners=False)[0, :, :, 0].T
        self.colors.append(color)
        self.weights.append(torch.where(usable, facing.clamp_min(0) ** 2, 0.0))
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
        cfg = self.cfg
        colors = torch.stack(self.colors)  # (V, T, 3); the first photo is the front one
        weights = torch.stack(self.weights)  # (V, T)
        for i in range(1, len(colors)):  # match each photo's exposure to the first on what both see well
            both = (weights[0] > cfg.match_weight) & (weights[i] > cfg.match_weight)
            if both.sum() > 1000:
                ratio = colors[0][both].median(0).values / colors[i][both].median(0).values.clamp_min(1e-3)
                colors[i] = (colors[i] * ratio.clamp(*cfg.gain_limits)).clamp(0, 1)
        total = weights.sum(0)
        mixed = (weights[..., None] * colors).sum(0) / total.clamp_min(1e-8)[:, None]

        size = self.texels.size
        index = torch.as_tensor(self.texels.index, dtype=torch.long, device=self.dev)
        rgb = torch.zeros(3, size * size, device=self.dev)
        alpha = torch.zeros(1, size * size, device=self.dev)
        rgb[:, index] = mixed.T
        alpha[0, index] = (total / cfg.full_weight).clamp(0, 1)
        out = push_pull(rgb.view(3, size, size), alpha.view(1, size, size))
        return (out.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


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
