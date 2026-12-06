"""Skin relief: a tangent-space normal map from the texture's finest detail, for the GLB's material.

The texture has the photos' pores, fine lines and creases, but painted flat: the app's light does not catch
them. Here they become a small relief. Its height is the texture's luminance detail below about 1.5 mm (the
baker's split between its two bands), as a fraction of the brightness around it: darker marks go in, by
``DEPTH_MM`` per unit of that fraction, softly limited. Lighter ones (highlights, the skin between pores)
stay flat, so no reflection ever turns into a bump. The height's slope, in mm per mm (the size of a texel in
mm differs from part to part of the UV map), gives the normals.

Only on skin: the face, the neck and the ears. None on the scalp (the hair zone), the eyeballs and the lids'
rims, half around the eyes, little on the lips, and none where the detail is not skin's: where it is much
stronger than plain skin's (brows, lashes, beard, the hairline's strands) or the skin much darker (hair,
nostrils, deep shadow). It fades out at the UV islands' edges, so the seams draw no line.

The map follows glTF 2.0 (``material.normalTexture``): +X along u, +Y toward the image's top row, +Z out of
the surface. The mesh has no TANGENT attribute: three.js then builds the tangent frame from screen-space
derivatives, and its GLTFLoader turns the map's Y around to fit (``normalScale.y = -scale``). An app that
makes its own material must copy that ``normalScale`` too, not set a new one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.texels import TexelMap

# The strength, the one setting to tune: mm a mark goes in per unit of its darkness relative to the skin
# around it. A pore 10 % darker than its surroundings goes about 0.09 mm in. Over a face half the texels tilt
# less than 2 degrees, one in a hundred more than 12 (p02). Subtle on purpose: real skin, not leather; 0.4
# hardly shows, 1.2 starts to look rough. 0 makes the map flat. The app can scale it with ``normalScale``.
DEPTH_MM = 1.0
NORMAL_SIZE = 2048  # the normal map is this many texels wide (the texture's size or less)
LUMA = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class SkinNormalSettings:
    split_texels: float = 8.0  # the detail is what a blur of this sigma (texels of 2048: ~1.5 mm) takes away
    highlight: float = 0.04  # brighter than the blur by more than this is a highlight: left out of the blur
    # A mark counts softly up to this much darker: a pore fully, a stray hair or a mole not much more.
    dark_limit: float = 0.15
    rough_texels: float = 16.0  # the detail's strength is measured over this blur (~3 mm)
    # Full relief where the detail is up to the first times plain skin's, none from the second: hair.
    rough: tuple[float, float] = (1.6, 2.6)
    spread_texels: float = 6.0  # the hair gate reaches this far (texels of 2048: ~1 mm) around hair
    # A stray hair: marks this much darker than around (more than a fine wrinkle) that line up over
    # ``strand_texels`` (texels of 2048).
    strand_dark: float = 0.12
    strand_texels: float = 3.0
    rough_floor: float = 0.01  # plain skin's detail counts as at least this (a blurred photo has none)
    # None where the skin's tone is below the first fraction of plain skin's, full from the second.
    tone: tuple[float, float] = (0.45, 0.7)
    border_texels: float = 8.0  # fades to flat over this many texels (of 2048) inside a UV island's edge
    fade_mm: float = 5.0  # the regions without relief fade in over this distance on the head
    lips: float = 0.25  # on the lips, this fraction of the relief
    eyes: float = 0.5  # on FLAME's eye region (the lids, the skin under the eyes, the crow's feet)
    # None this close to an eyeball (the lid's rim and lashes), full from this far.
    eyeball_mm: tuple[float, float] = (3.0, 8.0)


def skin_weights(
    vertices_mm: np.ndarray, masks: dict[str, np.ndarray], scalp: np.ndarray, settings=None
) -> np.ndarray:
    """(V,) how much relief each FLAME vertex gets: 1 on skin, 0 on the ``scalp`` (the hair zone), the
    eyeballs and right around them, ``eyes`` on the eye region, ``lips`` on the lips, fading over
    ``fade_mm`` from each region."""
    cfg = settings or SkinNormalSettings()
    vertices = np.asarray(vertices_mm, dtype=np.float64)
    out = np.ones(len(vertices))
    eyeballs = masks["left_eyeball"] | masks["right_eyeball"]

    def fade(where: np.ndarray, level: float, near: float, far: float) -> None:
        nonlocal out
        if where.any():
            t = np.clip((cKDTree(vertices[where]).query(vertices)[0] - near) / (far - near), 0, 1)
            out = np.minimum(out, level + (1 - level) * t * t * (3 - 2 * t))

    fade(np.asarray(scalp, bool), 0.0, 0.0, cfg.fade_mm)
    fade(masks["eye_region"], cfg.eyes, 0.0, cfg.fade_mm)
    fade(masks["lips"], cfg.lips, 0.0, cfg.fade_mm)
    fade(eyeballs, 0.0, *cfg.eyeball_mm)
    out[eyeballs] = 0.0
    return out


def skin_normal_map(
    texture: np.ndarray,
    texels: TexelMap,
    mesh: UVMesh,
    vertices_mm: np.ndarray,
    weights: np.ndarray,
    device: str | torch.device = "cpu",
    size: int = NORMAL_SIZE,
    depth_mm: float = DEPTH_MM,
    settings: SkinNormalSettings | None = None,
    plain: np.ndarray | None = None,
) -> np.ndarray | None:
    """The (size, size, 3) uint8 normal map of the (S, S, 3) uint8 ``texture`` baked on ``texels``, for
    FLAME ``vertices_mm`` (V, 3) and per-vertex relief ``weights`` (V,) (``skin_weights``). ``plain`` (V,)
    marks where the skin is plain skin, never beard (the forehead): its detail and tone are what the hair
    gates measure against; all of the skin if not given or too small. ``None`` if no texel is skin."""
    cfg = settings or SkinNormalSettings()
    dev = torch.device(device)
    full = texels.size
    if texture.shape[:2] != (full, full):
        raise ValueError(f"the texture is {texture.shape[:2]}, the texel map {full}")
    scale = full / 2048  # the settings' texel counts are for a 2048 map
    coarse = _coarse(texels)
    points = np.asarray(vertices_mm, dtype=np.float64)[mesh.source]
    plain = np.ones(len(weights)) if plain is None else np.asarray(plain, dtype=np.float64)
    per_vertex = np.stack([np.asarray(weights, dtype=np.float64), plain], 1)[mesh.source]
    per_split = np.concatenate([per_vertex, _texel_mm(mesh, points, full)[:, None]], 1)
    small = coarse.on_surface(per_split)  # (t, 3) at a quarter of the size
    weight, plain_skin, texel_mm = _upsampled(coarse, small, full, dev)
    cover = _border(texels, cfg.border_texels * scale, dev)
    weight = weight * cover
    skin = weight > 0.9
    if int(skin.sum()) < 100:
        return None
    reference = skin & (plain_skin > 0.5)
    reference = reference if int(reference.sum()) >= 1000 else skin

    rgb = torch.as_tensor(np.require(texture, requirements="W"), device=dev).float() / 255
    lum = (rgb @ torch.tensor(LUMA, device=dev))[None, None]  # (1, 1, S, S)
    inside = (cover > 0).float()[None, None]
    sigma = cfg.split_texels * scale
    low = _normalized_blur(lum, inside, sigma)
    lum = torch.minimum(lum, low * (1 + cfg.highlight))  # highlights out of the mean: no dark ring around one
    low = _normalized_blur(lum, inside, sigma).clamp_min(1e-3)
    # Lighter than around is flat skin, never a bump; darker goes in, softly limited.
    dark = (1 - lum / low).clamp_min(0) * inside
    detail = -cfg.dark_limit * torch.tanh(dark / cfg.dark_limit)

    # Hair is much rougher than skin (a hair is far darker than a pore), or darker. The gate is taken
    # down over ``spread_texels`` around such places too: the stray hairs at a brow's or a beard's edge.
    rough = _normalized_blur(dark**2, inside, cfg.rough_texels * scale).sqrt()
    plain_rough = _median(rough[0, 0][reference])
    plain_tone = _median(low[0, 0][reference])
    gate = _ramp(rough / plain_rough.clamp_min(cfg.rough_floor), *cfg.rough[::-1])
    gate = gate * _ramp(low / plain_tone.clamp_min(1e-3), *cfg.tone)
    sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev) / 8
    kernels = torch.stack([sobel, sobel.T])[:, None]  # d/dcolumn, d/drow
    gate = gate * (1 - _strands(dark, kernels, cfg.strand_dark, cfg.strand_texels * scale))
    reach = max(1, round(cfg.spread_texels * scale))
    gate = -F.max_pool2d(-gate, 2 * reach + 1, 1, reach)
    gate = F.avg_pool2d(gate, 2 * reach + 1, 1, reach, count_include_pad=False)
    weight = weight * gate[0, 0]

    # Sobel slopes of the height (mm per texel), then per mm. Rows run down the image, the map's +Y up it.
    slope = F.conv2d(F.pad(depth_mm * detail, (1, 1, 1, 1), mode="replicate"), kernels)[0]
    slope = slope * (weight / texel_mm.clamp_min(1e-3))
    normal = torch.stack([-slope[0], slope[1], torch.ones_like(slope[0])])  # (3, S, S)
    normal = F.normalize(normal, dim=0)
    if size < full:  # averaged down: finer bumps still darken and lighten as a mipmap would
        normal = F.normalize(F.avg_pool2d(normal[None], full // size)[0], dim=0)
    return ((normal * 0.5 + 0.5) * 255 + 0.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()


def _strands(dark: torch.Tensor, kernels: torch.Tensor, floor: float, sigma: float) -> torch.Tensor:
    """(1, 1, S, S) 0..1: where the marks darker than ``floor`` line up (a stray hair on the skin), not
    where they are dots (pores, however dark) or fainter lines (fine wrinkles). The coherence of the
    structure tensor of those marks over ``sigma`` texels, where there are such marks."""
    strong = (dark - floor).clamp_min(0)
    g = F.conv2d(F.pad(strong, (1, 1, 1, 1), mode="replicate"), kernels)
    gx, gy = g[:, :1], g[:, 1:]
    jxx, jyy, jxy = (_gauss(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    coherence = ((jxx - jyy) ** 2 + 4 * jxy**2).sqrt() / (jxx + jyy).clamp_min(1e-10)
    present = _ramp(_gauss(strong, sigma), 0.002, 0.01)
    return _ramp(coherence, 0.35, 0.65) * present


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Smooth step from 0 at ``lo`` to 1 at ``hi`` (falling when ``hi < lo``)."""
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _median(values: torch.Tensor) -> torch.Tensor:
    return values[:: max(1, len(values) // 1_000_000)].median()


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (1, 1, H, W), zero outside."""
    radius = max(1, int(3 * sigma + 0.5))
    taps = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=x.device) / sigma) ** 2)
    taps = (taps / taps.sum()).to(x.dtype)
    x = F.conv2d(x, taps.view(1, 1, 1, -1), padding=(0, radius))
    return F.conv2d(x, taps.view(1, 1, -1, 1), padding=(radius, 0))


def _normalized_blur(x: torch.Tensor, inside: torch.Tensor, sigma: float) -> torch.Tensor:
    """The blur of ``x`` over the covered texels only: the gaps between UV islands do not darken it."""
    return _gauss(x * inside, sigma) / _gauss(inside, sigma).clamp_min(1e-6)


def _texel_mm(mesh: UVMesh, points_mm: np.ndarray, size: int) -> np.ndarray:
    """(N,) mm per texel around each split vertex: the square root of the area ratio of its triangles."""
    faces = mesh.faces
    p, uv = points_mm[faces], mesh.uv[faces] * size
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    flat = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    per_face = np.sqrt(area / np.maximum(flat, 1e-9))
    n = mesh.n_vertices
    total = np.bincount(faces.ravel(), np.repeat(per_face * flat, 3), n)
    count = np.bincount(faces.ravel(), np.repeat(flat, 3), n)
    middle = float(np.median(per_face[flat > 0])) if (flat > 0).any() else 1.0
    out = np.where(count > 0, total / np.maximum(count, 1e-12), middle)
    return np.clip(out, 0.1 * middle, 10 * middle)


# Per texel map, what is the same for every head: its coarse copy and its border fade. Each entry holds the
# map itself too, so that its id is never reused by another one.
_CACHE: dict = {}


def _cached(key: tuple, texels: TexelMap, make):
    key = (*key, id(texels))
    if key not in _CACHE:
        _CACHE[key] = (texels, make())
    return _CACHE[key][1]


def _coarse(texels: TexelMap) -> TexelMap:
    """The texels at every fourth row and column (``size`` // 4): the smooth inputs need no more."""

    def make() -> TexelMap:
        step = max(1, texels.size // 512)
        row, col = texels.index // texels.size, texels.index % texels.size
        take = (row % step == step // 2) & (col % step == step // 2)
        index = (row[take] // step) * (texels.size // step) + col[take] // step
        return TexelMap(texels.size // step, index, texels.corners[take], texels.bary[take])

    return _cached(("coarse",), texels, make)


def _upsampled(coarse: TexelMap, values: np.ndarray, full: int, dev: torch.device) -> tuple:
    """Per-texel values (t, C) of the coarse map as (C) images of ``full`` size, spread past the islands'
    edges so that the interpolation does not fade them."""
    s, c = coarse.size, values.shape[1]
    image = torch.zeros(c + 1, s * s, device=dev)
    index = torch.as_tensor(coarse.index, dtype=torch.long, device=dev)
    image[:c, index] = torch.as_tensor(values.T, dtype=torch.float32, device=dev)
    image[c, index] = 1.0
    image = image.view(1, c + 1, s, s)
    for _ in range(2):  # two texels outward, so the bilinear step at the edge reads values, not zeros
        grown = F.avg_pool2d(image, 3, 1, 1)
        image = torch.where(
            image[:, c:] > 0, image, grown / grown[:, c:].clamp_min(1e-6) * (grown[:, c:] > 0)
        )
    image = F.interpolate(image, size=(full, full), mode="bilinear", align_corners=False)[0]
    known = image[c].clamp_min(1e-6)
    return tuple(image[i] / known * (image[c] > 0) for i in range(c))


def _border(texels: TexelMap, reach: float, dev: torch.device) -> torch.Tensor:
    """(S, S): 0 off the islands and at their edges, rising to 1 ``reach`` texels inside."""

    def make() -> torch.Tensor:
        from scipy.ndimage import distance_transform_edt

        cover = np.zeros(texels.size * texels.size, bool)
        cover[texels.index] = True
        far = distance_transform_edt(cover.reshape(texels.size, texels.size))
        t = np.clip((far - 1) / max(reach, 1e-6), 0, 1)
        return torch.as_tensor((t * t * (3 - 2 * t)).astype(np.float32), device=dev)

    return _cached(("border", reach, str(dev)), texels, make)
