"""Bake the head's texture from the photos: project, weigh, match colors, blend, fill.

Every covered texel is a point on the fitted head. For each photo it is projected through that photo's
fitted camera and its color is read where it lands (bilinear). Its weight is how squarely the surface faces
the camera (cos^2, fading to nothing at ``min_facing``). The weight is zero where the head itself hides the
point (a depth buffer of the texel points) and where the segmenter says the pixel is background, clothes or
an accessory such as an earring. It also fades to zero toward the head's outline in the photo, toward those
pixels, and toward any nearer part of the head close by in the photo. The fit is never exact: an ear in the
photo a few mm off the fitted ear would otherwise paint itself onto the neck behind it. The fading makes
every border between photos soft, so no line shows.

The photos' exposures are matched to the front one on the texels both see well. Blending has two bands, so
the photos do not smear into each other. The smooth colors (a few mm and up) are the weighted mean of all
photos: no seam. The fine detail comes from the photo that sees the texel best: no double images. The eyes'
detail, and the eyeballs entirely, come from the front photo when it sees them; small bright reflections on
the eyeballs are painted over from the iris around them, as they belong to the room and not to the eye.

What no photo saw (back and top of the head, under the chin, inside the nostrils) is filled on the closed
FLAME surface, not in the UV map, so the two sides of a UV seam always match. The seen colors spread a few
cm into the unseen part and fade to the person's typical skin or hair color beyond. The scalp is hair when
the photos show hair on it; the neck and the rest stay skin. Hair gets detail quilted from well-seen hair, so
it is not a blur. Hollows a photo does not see into (nostrils, ear folds) get the shade of how open they
are. Last, every UV island is padded outward with its own border colors, so filtering never pulls in the
color of a neighboring island.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.linalg import spsolve

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.segment import BACKGROUND, CLOTHES, FACE_SKIN, HAIR, OTHER
from noseme_ml.texture.texels import TexelMap

LUMA = (0.299, 0.587, 0.114)
KNOWN_PULL = 10.0  # in the fill, how hard a seen vertex holds its own color against its neighbors (per mm^2)


@dataclass(frozen=True)
class BakeSettings:
    # Which photo pixels a texel takes, and how much they weigh.
    min_facing: float = 0.25  # cosine between surface normal and view ray below which a photo is not used
    facing_ramp: float = 0.2  # the weight rises from 0 at min_facing to the full cos^2 this much higher
    depth_cell_px: int = 4  # the depth buffer and the masks work on cells of this many photo pixels
    depth_tolerance_mm: float = 3.0  # a point this far behind the nearest one in its cell is still visible
    outline_cells: tuple[int, int] = (
        2,
        8,
    )  # weight 0 this close to the head's outline in the photo, full beyond
    edge_jump_mm: float = 12.0  # a surface this much nearer, close by in the photo, is an occluding edge
    edge_cells: int = 10  # the weight rises from 0 at such an edge to full this many cells away
    mask_cells: tuple[int, int] = (1, 6)  # the same ramp away from background, clothes and accessories
    ear_margin_mm: float = 8.0  # around the ear, about 2.3x this far, the scalp takes hair pixels only
    # Blending.
    full_weight: float = 0.3  # summed weight at which a texel is fully photo; below it, mixed with the fill
    gain_limits: tuple[float, float] = (0.7, 1.4)  # per-channel exposure correction of a photo
    match_weight: float = 0.3  # both photos must weigh at least this on a texel to compare its colors
    smooth_texels: float = 8.0  # the two bands split at this blur (sigma in texels of 2048: about 1.5 mm)
    detail_power: float = 8.0  # the detail band takes the photos' weights to this power: the best one wins
    highlight: float = 0.18  # on the eyeballs, a spot this much brighter than around it is a reflection
    highlight_texels: int = 15  # reflections up to this size (texels) are painted over
    # Filling what no photo saw.
    fill_reach_mm: float = 25.0  # seen colors carry about this far into the unseen part
    hair_reach_mm: float = 10.0  # seen hair, or skin, carries this far before the scalp decides
    has_hair: float = 0.3  # share of the seen scalp that must be hair to fill the unseen scalp with hair
    swatch_texels: int = 64  # side of the squares whose detail is quilted into filled hair and skin
    skin_detail: float = 0.8  # strength of the skin detail quilted into filled skin (hair gets 1)
    occlusion_directions: int = 48  # directions tried to find how open each vertex is
    open_shade: tuple[float, float, float] = (0.2, 0.75, 0.15)  # openness at which the fill is darkest, at
    # which it is not darkened at all, and that darkest factor
    pad_texels: int = 8  # each UV island is padded outward this far with its own border colors


class TextureBaker:
    """Add the photos one by one (``add``), the front one first; then ``finish`` gives the texture."""

    def __init__(
        self,
        texels: TexelMap,
        mesh: UVMesh,
        points_mm: np.ndarray,
        normals: np.ndarray,
        device: str | torch.device = "cpu",
        settings: BakeSettings | None = None,
        regions: dict[str, np.ndarray] | None = None,
    ):
        """``points_mm``, ``normals`` and the ``regions`` masks (``scalp``, ``eyes``, ``eyeballs``, ``ears``:
        1 inside) are per split vertex of ``mesh``, in the frame the cameras use. A texel is in a region when
        its triangle mostly is."""
        self.texels, self.dev, self.cfg = texels, torch.device(device), settings or BakeSettings()
        dev = self.dev
        # The closed FLAME surface behind the split vertices: the fill works on it, so it has no UV seams.
        self.index, split_corners, self.corners, self.bary = _texel_tensors(texels, mesh, dev)
        source = np.asarray(mesh.source)
        self.n_vertices = n = int(source.max()) + 1

        def on(per_split: np.ndarray) -> torch.Tensor:  # (N, D) -> (T, D) on the texels
            values = torch.as_tensor(per_split, dtype=torch.float32, device=dev)
            return (self.bary[..., None] * values[split_corners]).sum(1)

        self.points = on(points_mm)  # (T, 3)
        self.normals = F.normalize(on(normals), dim=1)
        regions = {k: np.asarray(v, float) for k, v in (regions or {}).items()}
        self.regions = {k: on(v[:, None])[:, 0] > 0.5 for k, v in regions.items()}
        self.vertices, self.vertex_normals = np.zeros((n, 3)), np.zeros((n, 3))
        self.vertices[source], self.vertex_normals[source] = points_mm, normals
        self.vertex_normals /= np.maximum(np.linalg.norm(self.vertex_normals, axis=1, keepdims=True), 1e-9)
        self.vertex_regions = {}
        for k, v in regions.items():
            self.vertex_regions[k] = np.zeros(n)
            self.vertex_regions[k][source] = v
        self.laplacian = _laplacian(self.vertices, source[mesh.faces])
        self.openness = self._openness()  # (V,) 1 on an open surface, low in a hollow
        self.open_texels = self._on_texels(self.openness)
        self.near_ear = torch.zeros_like(self.open_texels)  # (T,) 1 on the ears, fading out around them
        if "ears" in self.regions:
            ears = self.vertex_regions["ears"]
            near = self._solve(ears, np.ones((n, 1)), 0.0, self.cfg.ear_margin_mm)
            self.near_ear = ((self._on_texels(near)[:, 0] - 0.1) / 0.9).clamp(0, 1)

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
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)

        cs = cfg.depth_cell_px
        rows, cols = h // cs + 1, w // cs + 1
        cell = (v.clamp(0, h - 1) // cs).long() * cols + (u.clamp(0, w - 1) // cs).long()
        front = inside & (facing > 0)  # every surface turned toward the camera can hide another
        nearest = torch.full((rows * cols,), float("inf"), device=dev)
        nearest = nearest.scatter_reduce(0, cell[front], z[front], "amin").view(1, 1, rows, cols)
        factor = self._clear_of_edges(nearest, cell, z)
        ramp = ((facing - cfg.min_facing) / cfg.facing_ramp).clamp(0, 1)
        weight = torch.where(inside, facing.clamp_min(0) ** 2 * ramp * factor, 0.0)

        photo = torch.from_numpy(np.require(rgb, requirements="W")).to(dev)  # PIL arrays are read-only
        image = photo.permute(2, 0, 1)[None].float() / 255
        if "ears" in self.regions:
            # The ears are not among the landmarks: the fitted ear can sit 10 mm or more off the real one, and
            # the photo's ear would slide over it. The ears are filled instead, shaded by their own hollows.
            weight = weight * ~self.regions["ears"]
        hair = torch.zeros_like(u)
        if classes is not None:
            labels = torch.as_tensor(classes, device=dev)
            bad = (labels == BACKGROUND) | (labels == CLOTHES) | (labels == OTHER)
            share = F.avg_pool2d(bad[None, None].float(), cs, ceil_mode=True)
            share = F.pad(share, (0, cols - share.shape[-1], 0, rows - share.shape[-2]))
            weight = weight * _ramp((share < 0.5).float(), *cfg.mask_cells).view(-1)[cell]
            pixel = v.long().clamp(0, h - 1), u.long().clamp(0, w - 1)
            label = labels[pixel]
            weight = weight * ~bad[pixel]
            hair = (label == HAIR).float()
            if "scalp" in self.regions:  # skin on the scalp right around the ear is the real ear, off the fit
                weight = weight * ~(self.regions["scalp"] & (self.near_ear > 0) & (label != HAIR))

        grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], 1)[None, :, None]  # pixel edges at -1 and 1
        color = F.grid_sample(image, grid, mode="bilinear", align_corners=False)[0, :, :, 0].T
        self.colors.append(color)
        self.weights.append(weight)
        self.hair.append(hair)
        return float((weight > 0).float().mean())

    def _clear_of_edges(self, nearest: torch.Tensor, cell: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """0 where a nearer part of the head hides the point (the nearest depth in the 3 x 3 cells around),
        rising to 1 away from any much nearer surface and from the head's outline in the photo."""
        cfg = self.cfg
        near = _min_pool(nearest)
        visible = (depth <= near.view(-1)[cell] + cfg.depth_tolerance_mm).float()
        clear = torch.zeros_like(depth)
        for _ in range(cfg.edge_cells):  # radius 1, 2, ... cells: still no surface much nearer?
            clear += (near.view(-1)[cell] > depth - cfg.edge_jump_mm).float()
            near = _min_pool(near)
        outline = _ramp(torch.isfinite(nearest).float(), *cfg.outline_cells).view(-1)[cell]
        return visible * clear / cfg.edge_cells * outline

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
        front = weights[0] > 0
        if "eyeballs" in self.regions:  # each photo has its own reflections on the eyes: the front one only
            weights[1:, self.regions["eyeballs"] & front] = 0
        detail = weights.clone()
        if "eyes" in self.regions:  # the lids' and lashes' detail from the front photo too
            detail[1:, self.regions["eyes"] & front] = 0
        total = weights.sum(0)
        hair = (weights * torch.stack(self.hair)).sum(0) / total.clamp_min(1e-8)
        seen = (total / cfg.full_weight).clamp(0, 1)

        color = self._two_bands(colors, weights, detail)
        if "eyeballs" in self.regions:
            color = self._without_reflections(color, self.regions["eyeballs"] & (total > 0))
        out = self._with_fill(color, seen, hair)
        return (self._padded(out).clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()

    def _image(self, values: torch.Tensor) -> torch.Tensor:
        """(T, C) texel values -> (C, size, size), zero off the texels."""
        size = self.texels.size
        out = torch.zeros(values.shape[1], size * size, device=self.dev)
        out[:, self.index] = values.T
        return out.view(-1, size, size)

    def _at_texels(self, image: torch.Tensor) -> torch.Tensor:
        """(C, size, size) -> (T, C)."""
        return image.reshape(image.shape[0], -1)[:, self.index].T

    def _two_bands(self, colors: torch.Tensor, weights: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        """Smooth band: the weighted mean of every photo. Detail band: the photo that sees the texel best
        (its detail weight to a high power). (T, 3)."""
        smooth_sum = torch.zeros_like(colors[0])
        detail_sum = torch.zeros_like(colors[0])
        power_sum = torch.zeros_like(weights[0])
        for color, weight, best in zip(colors, weights, detail, strict=True):
            low = self._low(color, weight)
            power = best**self.cfg.detail_power
            smooth_sum += weight[:, None] * low
            detail_sum += power[:, None] * (color - low)
            power_sum += power
        smooth = smooth_sum / weights.sum(0).clamp_min(1e-8)[:, None]
        return smooth + detail_sum / power_sum.clamp_min(1e-30)[:, None]

    def _low(self, values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The weighted Gaussian blur of texel values in the UV map, at a quarter of its size. (T, C)."""
        step = 4 if self.texels.size >= 256 else 1
        num = F.avg_pool2d(self._image(values * weight[:, None])[None], step)
        den = F.avg_pool2d(self._image(weight[:, None])[None], step)
        sigma = self.cfg.smooth_texels / step
        low = _gauss(num, sigma) / _gauss(den, sigma).clamp_min(1e-6)
        low = F.interpolate(low, scale_factor=step, mode="bilinear", align_corners=False)[0]
        return self._at_texels(low)

    def _without_reflections(self, color: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        """Paint over small bright spots on the eyeballs (a white top-hat: brighter than what an opening of
        ``highlight_texels`` keeps) from the colors around them."""
        cfg = self.cfg
        k = cfg.highlight_texels | 1
        lum = self._image(color @ torch.tensor(LUMA, device=self.dev)[:, None])
        mask = self._image(where.float()[:, None])
        rows = torch.nonzero(mask[0].any(1))[:, 0]
        if len(rows) == 0:
            return color
        r0, r1 = int(rows.min()), int(rows.max()) + 1  # the eyeballs' rows of the map, to keep this cheap
        part, inside = lum[:, r0:r1], mask[:, r0:r1] > 0
        eroded = -F.max_pool2d(-torch.where(inside, part, 1.0)[None], k, 1, k // 2)[0]
        opened = F.max_pool2d(torch.where(inside, eroded, 0.0)[None], k, 1, k // 2)[0]
        spot = ((part - opened > cfg.highlight) & inside).float()
        spot = F.max_pool2d(spot[None], 5, 1, 2)[0] * inside  # and the soft rim around each spot
        spots = torch.zeros_like(mask)
        spots[:, r0:r1] = spot
        filled = push_pull(self._image(color), mask * (1 - spots))
        replace = self._at_texels(spots)[:, 0] > 0
        out = color.clone()
        out[replace] = self._at_texels(filled)[replace]
        return out

    def _with_fill(self, color: torch.Tensor, seen: torch.Tensor, hair: torch.Tensor) -> torch.Tensor:
        """Seen colors where seen, the fill elsewhere, mixed by how well seen. (T, 3)."""
        cfg = self.cfg
        shade = self._on_texels(self._shade())  # (T,) how much a hollow darkens the fill
        is_hair = (hair > 0.5).float()
        well = seen > 0.9
        eyes = self.regions.get("eyes", torch.zeros_like(well))
        skin_ref = _median(color[well & (is_hair == 0) & ~eyes], fallback=(0.75, 0.6, 0.5))
        hair_ref = _median(color[well & (is_hair > 0)], fallback=tuple(0.3 * x for x in skin_ref.tolist()))
        albedo = (color / shade[:, None]).clamp(0, 1.5)  # the seen colors are shaded already: undo it
        skin = self._mesh_fill(albedo, seen * (1 - is_hair), skin_ref, cfg.fill_reach_mm)
        hair_fill = self._mesh_fill(albedo, seen * is_hair, hair_ref, cfg.fill_reach_mm)

        prior = np.zeros(self.n_vertices)  # where the unseen part is hair: the scalp, if the person has hair
        if "scalp" in self.regions:
            scalp = self.regions["scalp"]
            seen_scalp = (seen * scalp).sum()
            if seen_scalp > 0 and (seen * scalp * is_hair).sum() / seen_scalp > cfg.has_hair:
                prior = self.vertex_regions["scalp"]
        # An ear is never hair, and its skin says nothing about the scalp next to it.
        not_ear = (~self.regions["ears"]).float() if "ears" in self.regions else torch.ones_like(seen)
        hairy = self._mesh_fill(hair[:, None], seen * not_ear, prior[:, None], cfg.hair_reach_mm)[:, 0]
        hairy = ((hairy - 0.3) / 0.4).clamp(0, 1)
        hairy = hairy * hairy * (3 - 2 * hairy) * not_ear
        image = self._image(color)
        hair_quilt = self._at_texels(self._detail_quilt(image, self._image((seen * is_hair)[:, None])))
        calm = self._calm(color, well & (is_hair == 0) & ~eyes)  # skin detail from pores, not from brows
        skin_quilt = self._at_texels(self._detail_quilt(image, self._image(calm[:, None]))) * cfg.skin_detail
        fill = hairy[:, None] * (hair_fill + hair_quilt) + (1 - hairy[:, None]) * (skin + skin_quilt)
        return seen[:, None] * color + (1 - seen[:, None]) * fill * shade[:, None]

    def _calm(self, color: torch.Tensor, skin: torch.Tensor) -> torch.Tensor:
        """(T,) 1 on the calmer half of the well-seen skin: least fine detail around (17 texels). Beard,
        brows, lash lines and the edges of the nostrils and lips are left out; plain skin and pores stay."""
        if skin.sum() < 1000:
            return torch.zeros_like(skin, dtype=torch.float32)
        lum = color @ torch.tensor(LUMA, device=self.dev)
        detail = (lum - self._low(lum[:, None], skin.float())[:, 0]).abs() * skin
        around = lambda x: self._at_texels(F.avg_pool2d(self._image(x[:, None])[None], 17, 1, 8)[0])[:, 0]  # noqa: E731
        energy = around(detail) / around(skin.float()).clamp_min(1e-6)
        return (skin & (energy < _median(energy[skin][:, None], fallback=(0.0,))[0])).float()

    def _on_texels(self, per_vertex: torch.Tensor) -> torch.Tensor:
        """(V, ...) FLAME vertex values interpolated to the texels."""
        weights = self.bary.view(*self.bary.shape, *([1] * (per_vertex.dim() - 1)))
        return (weights * per_vertex[self.corners]).sum(1)

    def _mesh_fill(self, values: torch.Tensor, known: torch.Tensor, prior, reach_mm: float) -> torch.Tensor:
        """Fill on the FLAME surface: (T, C) texel ``values`` known by ``known`` (0..1) -> (T, C) everywhere.
        Each vertex takes the known texels around it; ``_solve`` does the rest."""
        n, flat = self.n_vertices, self.corners.reshape(-1)
        part = self.bary * known[:, None]  # (T, 3)
        num = torch.zeros(n, values.shape[1], device=self.dev)
        num.index_add_(0, flat, (part[..., None] * values[:, None, :]).reshape(-1, values.shape[1]))
        den = torch.zeros(n, device=self.dev).index_add_(0, flat, part.reshape(-1))
        cover = torch.zeros(n, device=self.dev).index_add_(0, flat, self.bary.reshape(-1))
        share = (den / cover.clamp_min(1e-8)).double().cpu().numpy()
        mean = (num / den.clamp_min(1e-8)[:, None]).double().cpu().numpy()
        return self._on_texels(self._solve(share, mean, prior, reach_mm))

    def _solve(self, share: np.ndarray, mean: np.ndarray, prior, reach_mm: float) -> torch.Tensor:
        """(V, C): vertices known by ``share`` (0..1) keep ``mean`` (V, C); the rest solve the screened
        Poisson equation (L + 1 / reach^2) x = prior / reach^2. Next to known vertices they carry their
        values, about ``reach_mm`` away they become ``prior`` (a number, (C,) or (V, C))."""
        prior = np.asarray(prior.cpu() if torch.is_tensor(prior) else prior, float)
        screen = 1.0 / reach_mm**2
        system = (self.laplacian + sparse.diags(KNOWN_PULL * share + screen)).tocsc()
        solved = spsolve(
            system, KNOWN_PULL * share[:, None] * mean + screen * np.broadcast_to(prior, mean.shape)
        )
        return torch.as_tensor(
            np.asarray(solved).reshape(len(share), -1), dtype=torch.float32, device=self.dev
        )

    def _shade(self) -> torch.Tensor:
        """(V,) darkening of the fill per vertex from how open the vertex is (ambient occlusion)."""
        dark, bright, darkest = self.cfg.open_shade
        return ((self.openness - dark) / (bright - dark)).clamp(darkest, 1)

    def _openness(self) -> torch.Tensor:
        """(V,) the cosine-weighted share of directions from which no part of the head hides a vertex: 1 on
        an open surface, low in a hollow such as a nostril. Depth buffers of the texel points, 1 mm cells."""
        dev = self.dev
        occluders = self.points[:: max(1, len(self.points) // 400_000)]
        vertices = torch.as_tensor(self.vertices, dtype=torch.float32, device=dev)
        normals = torch.as_tensor(self.vertex_normals, dtype=torch.float32, device=dev)
        extent = float(torch.cat([occluders, vertices]).abs().max()) + 5.0
        cells = int(2 * extent) + 1  # 1 mm cells
        open_sum, weight_sum = torch.zeros(len(vertices), device=dev), torch.zeros(len(vertices), device=dev)
        for d in _sphere(self.cfg.occlusion_directions, dev):
            cell, depth = _project(occluders, d, extent, cells)
            buffer = torch.full((cells * cells,), float("inf"), device=dev).scatter_reduce(
                0, cell, depth, "amin"
            )
            buffer = _min_pool(buffer.view(1, 1, cells, cells)).view(-1)
            cell, depth = _project(vertices, d, extent, cells)
            cos = normals @ d
            slope = (1 - cos**2).clamp_min(0).sqrt() / cos.clamp_min(0.2)
            visible = depth <= buffer[cell] + 2.0 + 3.0 * slope  # its own surface within the 3 mm around
            open_sum += cos.clamp_min(0) * visible
            weight_sum += cos.clamp_min(0)
        return open_sum / weight_sum.clamp_min(1e-8)

    def _padded(self, out: torch.Tensor) -> torch.Tensor:
        """(T, 3) -> (3, size, size). Each island grows ``pad_texels`` outward with its own border colors;
        the rest of the gaps between islands gets the smooth color around."""
        image, cover = self._image(out), self._image(torch.ones_like(out[:, :1]))
        for _ in range(self.cfg.pad_texels):
            total = F.avg_pool2d((image * cover)[None], 3, 1, 1)[0]
            count = F.avg_pool2d(cover[None], 3, 1, 1)[0]
            grow = (count > 0) & (cover == 0)
            image = torch.where(grow, total / count.clamp_min(1e-8), image)
            cover = torch.where(grow, 1.0, cover)
        return push_pull(image, cover)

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


def warm_up(texels: TexelMap, mesh: UVMesh, vertices_mm: np.ndarray) -> None:
    """Bake ``vertices_mm`` (FLAME, head frame) once from a small grey photo: the first real head then finds
    the texel map on the GPU and every kernel loaded."""
    from noseme_ml.export.mesh import vertex_normals

    device = "cuda" if torch.cuda.is_available() else "cpu"
    baker = TextureBaker(texels, mesh, mesh.split(vertices_mm), vertex_normals(vertices_mm, mesh), device)
    flip = np.diag([1.0, -1.0, -1.0])  # a camera on +Z looking back at the face (OpenCV axes)
    photo = np.full((256, 192, 3), 128, np.uint8)
    baker.add(
        photo,
        flip,
        np.array([0.0, 0.0, 600.0]),
        400.0,
        (96.0, 128.0),
        np.full((256, 192), FACE_SKIN, np.uint8),
    )
    baker.finish()


_DEVICE_CACHE: dict = {}  # the texel map's tensors on one device, kept between heads: the map never changes


def _texel_tensors(texels: TexelMap, mesh: UVMesh, device: torch.device) -> tuple[torch.Tensor, ...]:
    """(index, split corners, FLAME corners, barycentric weights) of the texels, as tensors on ``device``."""
    key = (id(texels), id(mesh.source), str(device))
    hit = _DEVICE_CACHE.get(key)
    if hit is None or hit[0] is not texels or hit[1] is not mesh.source:
        corners = torch.as_tensor(texels.corners, dtype=torch.long, device=device)
        source = torch.as_tensor(mesh.source, dtype=torch.long, device=device)
        tensors = (
            torch.as_tensor(texels.index, dtype=torch.long, device=device),
            corners,
            source[corners],
            torch.as_tensor(texels.bary, dtype=torch.float32, device=device),
        )
        _DEVICE_CACHE.clear()
        hit = _DEVICE_CACHE[key] = (texels, mesh.source, tensors)
    return hit[2]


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


def _min_pool(x: torch.Tensor) -> torch.Tensor:
    """The minimum over the 3 x 3 cells around, for (N, C, H, W)."""
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def _ramp(good: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """(1, 1, H, W) of 0 / 1 -> 0 within ``start`` cells of a cell that is not good, 1 from ``end`` on."""
    for _ in range(start):
        good = _min_pool(good)
    out = torch.zeros_like(good)
    for _ in range(end - start):
        good = _min_pool(good)
        out += good
    return out / max(end - start, 1)


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (N, C, H, W), zero outside."""
    radius = max(1, int(3 * sigma + 0.5))
    taps = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=x.device) / sigma) ** 2)
    taps = (taps / taps.sum()).to(x.dtype)
    c = x.shape[1]
    x = F.conv2d(x, taps.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, radius), groups=c)
    return F.conv2d(x, taps.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(radius, 0), groups=c)


def _median(colors: torch.Tensor, fallback: tuple[float, ...]) -> torch.Tensor:
    """The per-channel median of (N, C) values (a sample of a million at most), or ``fallback`` if none."""
    if len(colors) < 100:
        return torch.tensor(fallback, device=colors.device)
    return colors[:: max(1, len(colors) // 1_000_000)].median(0).values


def _project(
    points: torch.Tensor, d: torch.Tensor, extent: float, cells: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Parallel projection along -``d`` onto 1 mm cells: (flat cell, depth seen from far along d)."""
    a = F.normalize(torch.linalg.cross(d, torch.tensor([0.3, 0.5, 0.8], device=d.device)), dim=0)
    b = torch.linalg.cross(d, a)
    x = (points @ a + extent).long().clamp(0, cells - 1)
    y = (points @ b + extent).long().clamp(0, cells - 1)
    return y * cells + x, -(points @ d)


def _sphere(n: int, device) -> torch.Tensor:
    """(n, 3) directions spread evenly over the sphere (a Fibonacci lattice)."""
    i = torch.arange(n, dtype=torch.float32, device=device) + 0.5
    z = 1 - 2 * i / n
    r = (1 - z * z).sqrt()
    angle = i * np.pi * (3 - np.sqrt(5))
    return torch.stack([r * torch.cos(angle), r * torch.sin(angle), z], 1)


def _laplacian(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    """Graph Laplacian of the mesh with edge weights 1 / length^2 (mm): close to -div grad, in mm^-2."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges = np.unique(edges, axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    weight = 1.0 / np.maximum(length, 0.5) ** 2
    n = len(vertices)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    adjacency = sparse.coo_matrix((np.r_[weight, weight], (rows, cols)), shape=(n, n)).tocsr()
    return (sparse.diags(adjacency.sum(1).A1) - adjacency).tocsr()
