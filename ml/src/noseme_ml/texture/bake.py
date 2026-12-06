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
the photos show hair on it; the neck and the rest stay skin. Hair gets strands that run from the crown
(``strands``), so it is not a blur. Hollows a photo does not see into (ear folds) get the shade of how
open they are. The nose's underside takes the lit tone of its tip, and the nostrils are dark inside
(``_nose_underside``); a photo from below is lined up with the head by its nostrils (``_nostril_match``).
Last, every UV island is padded outward with its own border colors, so filtering never pulls in the color
of a neighboring island.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse.linalg import spsolve

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.segment import BACKGROUND, BODY_SKIN, CLOTHES, FACE_SKIN, HAIR, OTHER
from noseme_ml.texture.texels import TexelMap

LUMA = (0.299, 0.587, 0.114)
# MediaPipe face landmarks around each eye opening, along the upper lid and back along the lower one.
EYE_CONTOURS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
)
# Per eye, the landmarks that frame its opening: the two corners, the upper lid, the lower lid.
EYE_FRAMES = ((33, 133, 159, 145), (362, 263, 386, 374))
PUPIL = (0.04, 0.035, 0.03)  # the color of a pupil
IRIS, WHITE = (0.22, 0.15, 0.11), (0.74, 0.7, 0.66)  # an eye the front photo shows shut
EYE_GRID, EYE_REACH = 256, 4.5  # the polar grid of an eye: cells per side, out to 4.5 iris radii
EYE_BLUR = 4.0  # cells: the smooth base of an eye's color, under its fine detail
EYELID_MM = 10.0  # on the eyeballs, nearer surfaces up to this far in front (the lids) do not hide them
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
    mask_cells: tuple[int, int] = (2, 8)  # the same ramp away from background, clothes and accessories
    eye_margin_mm: float = 5.0  # around the eyes, the other photos' detail comes back over about this far
    lid_reach_mm: tuple[float, float] = (7.0, 11.0)  # the lids reach this far off the eyeball: fully, not
    ear_margin_mm: float = 8.0  # around the ear, about 2.3x this far, the scalp takes hair pixels only
    ear_photo: bool = True  # the ears take the photos' own ears, moved onto the fitted ones (``_ear_move``)
    ear_reach_mm: float = 14.0  # the photo's ear is looked for at most this far from the fitted one
    ear_sure: float = 0.72  # skin share on the moved ear minus that right outside it, to believe the move
    ear_shade: float = 0.8  # the fill in an ear's hollows is never darker than this: the app lights it too
    # How much darker or lighter the photos' light makes the filled ear where it faces away from it or
    # toward it. The app lights the ear itself: at 0.6 the ear's back, which no photo sees, was baked
    # half dark, a brown band beside the skin the photos show.
    ear_relief: tuple[float, float] = (0.85, 1.15)
    ear_detail: float = 0.04  # the photo's own ear keeps its finest detail up to about this much (0..1)
    # On and around the ears a photo's part fades in from its edge over about twice the first (sigma in
    # texels of 2048: 0.5 mm there), and the fill next to it takes its color over about 4 times the second
    # (1.5 mm): that much, and no more, or the folds the photos show fade too.
    ear_fade_texels: float = 4.0
    ear_blend_texels: float = 12.0
    ear_gain: tuple[float, float] = (
        0.7,
        1.4,
    )  # a photo's light on the ears is matched to the others' this far
    ear_hair: tuple[float, float] = (0.4, 0.8)  # share of hair the photos show where an ear is hair fill
    # Lining each photo up with the head by its landmarks.
    shift_facing: tuple[float, float] = (-0.05, 0.2)  # a landmark counts from this facing, fully from that
    shift_limit_mm: float = 8.0  # a landmark further than this from its place on the head is not believed
    # How hard a landmark's offset holds against its neighbors' (0..1). Softly: the landmarks are a mm or
    # two off each, and held hard, two of them 3 mm apart that disagree squeeze the photo between them
    # (smeared streaks and wavy hairs at the eyebrows' outer ends, steps in the lid's crease).
    shift_hold: float = 0.03
    shift_reach_mm: float = 20.0  # the offsets fade to nothing this far beyond the landmarks
    match_views: bool = True  # line each photo up with the ones before it by what both show
    match_seen: float = 0.12  # the weight both sides need on a texel to compare them
    match_band: float = 6.0  # the flow reads detail finer than this (texels of half the map)
    match_error: float = 1.0  # flow there and back must agree this well (texels of half the map)
    match_limit: float = 40.0  # a flow longer than this (texels) is not believed
    # The built eyes.
    catchlight: float = 0.6  # strength of the one small light painted on each iris (0: none)
    lid_shade: bool = True  # shade the eyeballs and the lids' rims by where the fitted lids are
    lid_shadow: float = 0.3  # how much darker the eyeball is right under the upper lid
    lid_shadow_mm: float = 1.2  # that shadow fades over this distance
    eye_pink: tuple[float, float, float] = (0.86, 0.6, 0.58)  # the corners' and the lower rim's tint
    lid_margin_mm: float = 3.2  # the lower lid's margin darkens toward the eye from this far off its opening
    lid_margin_dark: float = 0.5  # the margin's brightness against the eyeball, of the lid skin's below it
    lid_contact: float = 0.4  # how much darker the eyeball is right at the lower lid
    hidden_shade: float = 0.7  # the eyeball's brightness under the lids, away from the opening's edge
    white_lift: float = 1.5  # at most this much brighter is the white made, to undo the lids' shade on it
    lid_rim_mm: float = 3.0  # lid texels this close to an eyeball never read inside the photo's eye opening
    view_agrees: float = 0.1  # a photo agreeing less than this with the ones before it is left out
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
    strand_strength: float = 0.8  # the made hair's strands and locks against the seen hair's (1: the same)
    strand_limit: float = 0.3  # at most this share of the hair's color per strand or lock (shine is not hair)
    ragged_edge: float = 0.5  # how far strands reach over the soft edge between hair and skin (0: a line)
    swatch_texels: int = 64  # side of the squares whose detail is quilted into filled hair and skin
    skin_detail: float = 0.8  # strength of the skin detail quilted into filled skin (hair and beard get 1)
    beard_energy: float = 1.8  # in the beard zone, this many times the fine detail of plain skin is beard
    beard_detail: float = 0.02  # and at least this much fine detail (0..1), however smooth the skin is
    # Quilted beard squares keep their direction within this many degrees: stubble grows one way, and
    # squares turned at random cross their hairs into swirls.
    beard_turn_deg: float = 15.0
    underside_fade_texels: float = 16.0  # under the chin the photo fades into the fill over this (sigma)
    shadow_lift: float = 1.8  # at most this much brighter is the seen underside made (1: left as it is)
    has_beard: float = 0.2  # share of the seen beard zone that must be beard to fill the unseen part with it
    # The underside of the nose: the columella, the nostril sills and the alar base (``_nose_underside``).
    nose_facing: tuple[float, float] = (0.45, 0.7)  # a photo counts there from this facing, fully from that
    nostril_dark: tuple[float, float, float] = (0.13, 0.085, 0.08)  # the nostrils' inside, of the tip's tone
    nose_relief: float = 0.62  # the underside's own hollows darken its tone at most to this
    nose_tone_mm: float = 3.0  # from its edges, the skin around carries about this far onto the underside
    nose_crease: tuple[float, float, float] = (0.5, 0.25, 0.45)  # unseen: the darkest shade, the openness
    # at which it starts and over which it lightens
    nose_detail: tuple[float, float] = (0.035, 0.06)  # its fine detail is softly limited to this, unseen
    # and seen squarely: no streak of a stretched photo, no crease's shadow
    nostril_contrast: float = 25.0  # grey levels a photo's nostril is darker than the sills around it
    nostril_stretch: tuple[float, float] = (
        0.7,
        1.4,
    )  # the photo's nostril may be this much smaller or larger
    nostril_reach_mm: float = 8.0  # the nostrils' match fades out this far beyond them on the head
    occlusion_directions: int = 48  # directions tried to find how open each vertex is
    open_shade: tuple[float, float, float] = (0.2, 0.75, 0.15)  # openness at which the fill is darkest, at
    # which it is not darkened at all, and that darkest factor
    pad_texels: int = 8  # each UV island is padded outward this far with its own border colors


def under_chin(
    vertices_mm: np.ndarray,
    normals: np.ndarray,
    neck: np.ndarray,
    zone: np.ndarray,
    reach_mm: float = 45.0,
    down: float = 0.5,
) -> np.ndarray:
    """(V,) bool: the beard zone with the whole underside of the chin. ``hair.beard_zone`` ends 15 mm below
    the jaw's edge, but the skin between the chin and the throat runs 4 to 5 cm back, and a beard grows
    over all of it. That skin faces down (``normals`` (V, 3), -Y below ``-down``), more than the front of
    the throat below it does; it is taken up to ``reach_mm`` from the zone. ``neck``: FLAME's neck mask."""
    from scipy.spatial import cKDTree

    if not zone.any():
        return zone
    facing_down = neck & ~zone & (normals[:, 1] < -down)
    near, _ = cKDTree(vertices_mm[zone]).query(vertices_mm[facing_down])
    out = zone.copy()
    out[np.flatnonzero(facing_down)[near <= reach_mm]] = True
    return out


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
        anchors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        """``points_mm``, ``normals`` and the ``regions`` masks (``scalp``, ``eyes``, ``eyeballs``, ``ears``,
        ``beard``: 1 inside) are per split vertex of ``mesh``, in the frame the cameras use. A texel is in a
        region when its triangle mostly is. ``anchors`` are the MediaPipe landmarks on the head: their numbers
        (N,), the FLAME vertices of the triangle each lies in (N, 3) and its weights there (N, 3). With them
        every photo is shifted so that its landmarks land on the head's (``_landmark_shift``)."""
        self.texels, self.dev, self.cfg = texels, torch.device(device), settings or BakeSettings()
        dev = self.dev
        # The closed FLAME surface behind the split vertices: the fill works on it, so it has no UV seams.
        self.index, split_corners, self.corners, self.bary = _texel_tensors(texels, mesh, dev)
        source = np.asarray(mesh.source)
        self.n_vertices = n = int(source.max()) + 1

        def on(per_split: np.ndarray) -> torch.Tensor:  # (N, D) -> (T, D) on the texels
            values = torch.as_tensor(per_split, dtype=torch.float32, device=dev)
            return (self.bary[..., None] * values[split_corners]).sum(1)

        self.split_corners = split_corners
        self.split_points = torch.as_tensor(points_mm, dtype=torch.float32, device=dev)
        self.split_uv = torch.as_tensor(mesh.uv, dtype=torch.float32, device=dev)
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
        self.nose_under = torch.zeros_like(self.open_texels)  # (T,) 1 on the nose's underside, facing down
        self.nostrils = torch.zeros_like(self.open_texels)  # (T,) 1 inside the nostrils, 0 outside
        self.nose_near = torch.zeros_like(self.open_texels)  # (T,) the nose and the skin right around it
        self.nose_held: dict[int, torch.Tensor] = {}  # per photo whose nostrils were matched: (T,) how much
        # each texel's place is held by that match (``_lined_up`` leaves it)
        if "nose" in self.regions and self.vertex_regions["nose"].any():
            self._nose_parts(source[mesh.faces])
        self.near_ear = torch.zeros_like(self.open_texels)  # (T,) 1 on the ears, fading out around them
        self.below_ears = torch.zeros_like(self.open_texels)  # (T,) 1 under the earlobes, off the ears
        if "ears" in self.regions:
            ears = self.vertex_regions["ears"]
            near = self._solve(ears, np.ones((n, 1)), 0.0, self.cfg.ear_margin_mm)
            self.near_ear = ((self._on_texels(near)[:, 0] - 0.1) / 0.9).clamp(0, 1)
            # The whole ear is ear: on its rim and back the spread value falls to 0.7, and a part-moved,
            # part-filled rim read the photo a few mm off and took the scalp's fill.
            self.near_ear = torch.maximum(self.near_ear, self.regions["ears"].float())
            lobe = float(self.vertices[ears > 0.5, 1].min())
            # Softly, from 8 mm above the lobe's lowest point to 2 mm above it: a cut at one height drew a
            # level line across the cheek and the neck beside the lobe.
            below = ((lobe + 8.0 - self.points[:, 1]) / 6.0).clamp(0, 1)
            self.below_ears = below * ~self.regions["ears"]

        self.near_eyes = torch.zeros_like(self.near_ear)  # (T,) 1 around the eyes, fading out beyond
        if "eyes" in self.regions:
            near = self._solve(self.vertex_regions["eyes"], np.ones((n, 1)), 0.0, self.cfg.eye_margin_mm)
            near = ((self._on_texels(near)[:, 0] - 0.1) / 0.9).clamp(0, 1)
            self.near_eyes = torch.maximum(near, self.regions["eyes"].float())
        self.lid_rims = torch.zeros_like(self.near_ear, dtype=torch.bool)  # (T,) lids right at an eyeball
        self.in_balls = torch.zeros_like(self.lid_rims)  # (T,) the sockets: surface inside an eyeball
        if "eyeballs" in self.regions and "eyes" in self.regions:
            on_ball = self.vertex_regions["eyeballs"] > 0.5
            off_balls = torch.full_like(self.near_ear, float("inf"))  # (T,) mm off the nearer eyeball
            for sign in (1.0, -1.0):
                ball = self.vertices[on_ball & (sign * self.vertices[:, 0] > 0)]
                if len(ball) < 10:
                    continue
                middle = ball.mean(0)
                reach = float(np.linalg.norm(ball - middle, axis=1).mean()) + self.cfg.lid_rim_mm
                middle = torch.as_tensor(middle, dtype=torch.float32, device=dev)
                self.lid_rims |= (self.points - middle).norm(dim=1) < reach
                away = (self.points - middle).norm(dim=1) - (reach - self.cfg.lid_rim_mm)
                off_balls = torch.minimum(off_balls, away)
                self.in_balls |= away < 0
            self.lid_rims &= self.regions["eyes"] & ~self.regions["eyeballs"]
            self.in_balls &= ~self.regions["eyeballs"]
            # The eye region reaches up over the eyebrows, and their outer ends turn well away from the
            # front camera: its stretched pixels must not win there over a photo that sees them squarely.
            # "Around the eyes" is the lids and no more.
            near, far = self.cfg.lid_reach_mm
            if torch.isfinite(off_balls).all():
                self.near_eyes = self.near_eyes * ((far - off_balls) / (far - near)).clamp(0, 1)

        self.colors: list[torch.Tensor] = []  # (T, 3) in 0..1, per photo
        self.photos: list[torch.Tensor] = []  # (1, 3, H, W) in 0..1
        self.places: list[torch.Tensor] = []  # (T, 2) where each texel lands in the photo (x, y in pixels)
        self.shown: dict[
            int, tuple
        ] = {}  # per photo with classes: (labels, the ramp off its bad cells, columns)
        self.weights: list[torch.Tensor] = []  # (T,)
        self.hair: list[torch.Tensor] = []  # (T,) 1 where the photo shows hair
        self.ear_weights: list[torch.Tensor] = []  # (T,) skin the photo shows where the fitted ear lands
        self.ear_found: list[torch.Tensor] = []  # (T,) the side of the head whose ear the photo showed
        self.ear_sight: list[torch.Tensor] = []  # (T,) how plainly the photo sees its own ear's texels
        self.ear_hair: list[torch.Tensor] = []  # (T,) that, times how much hair it shows there
        self.eye_view: dict | None = None  # the front photo, its camera, eye openings and irises
        self.anchors = None
        if anchors is not None:
            ids, corners, weights = anchors
            self.anchors = (
                torch.as_tensor(np.asarray(ids), dtype=torch.long, device=dev),
                torch.as_tensor(np.asarray(corners), dtype=torch.long, device=dev),
                torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=dev),
            )

    def add(
        self,
        rgb: np.ndarray,
        rotation: np.ndarray,
        translation: np.ndarray,
        focal_px: float,
        center_px: tuple[float, float],
        classes: np.ndarray | None = None,
        landmarks_px: np.ndarray | None = None,
        leave_out: str | None = None,
    ) -> float:
        """Project the texels into one photo (H, W, 3 uint8), with its segmenter classes (H, W) and its
        MediaPipe landmarks (x, y in pixels) if known. ``leave_out``: a region this photo gives nothing
        to. Returns the share of texels it sees."""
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
        # A surface that slopes away from the camera is itself deeper at one end of a cell than at the
        # other: that much is not another surface in front of it. On a small photo a cell is several mm
        # wide, and without this a cheek or a temple hid itself, in a pattern of the cells.
        slope = (1 - facing**2).clamp_min(0).sqrt() / facing.clamp_min(cfg.min_facing)
        slack = cs * z / focal_px * slope * ~self.in_balls  # the sockets stay behind the eyeballs
        factor = self._clear_of_edges(nearest, cell, z, slack)
        if "eyeballs" in self.regions:  # the fitted lids hide nothing: the real eye opening decides (below)
            loose = (z <= _min_pool(nearest).view(-1)[cell] + EYELID_MM).float()
            factor = torch.where(self.regions["eyeballs"], loose, factor)
        ramp = ((facing - cfg.min_facing) / cfg.facing_ramp).clamp(0, 1)
        weight = torch.where(inside, facing.clamp_min(0) ** 2 * ramp * factor, 0.0)
        if leave_out is not None:
            weight = weight * ~self.regions[leave_out]
        weight = weight * self._nose_facing(facing)
        in_sight = inside & (z <= _min_pool(nearest).view(-1)[cell] + cfg.depth_tolerance_mm)
        at = u, v  # where the fitted head puts each texel in the photo
        if landmarks_px is not None and self.anchors is not None:
            # The fit is never exact. From here on (u, v) is where the photo shows the texel's point, not
            # where the fitted head puts it: the photo's features land on the head's own.
            shift = self._landmark_shift(landmarks_px, rot, translation, focal_px, center_px)
            u, v = u + shift[:, 0], v + shift[:, 1]
            weight = weight * ((u >= 0) & (u < w) & (v >= 0) & (v < h))
        matched = self._nostril_match(rgb, u, v, facing, in_sight)
        if matched is not None:  # a photo from below: its nostrils land on the head's
            shift, self.nose_held[len(self.colors)], keep = matched
            u, v = u + shift[:, 0], v + shift[:, 1]
            weight = weight * keep * ((u >= 0) & (u < w) & (v >= 0) & (v < h))
            # Around the nose it gives the underside only: on the wings' sides and the creases next to
            # them it shows the room's shadows, which the slot photos do not.
            weight = weight * (1 - self.nose_near * (1 - (2 * self.nose_under).clamp(max=1)))
        own_ear = torch.zeros_like(inside)  # ear texels that read the photo's own ear
        moved = torch.zeros_like(inside)  # the side of the head whose ear was found in the photo
        plain = None  # the weight of a texel by its facing and whether the photo sees it, and nothing else
        if classes is not None and "ears" in self.regions and cfg.ear_photo:
            skin = torch.as_tensor((classes == FACE_SKIN) | (classes == BODY_SKIN), device=dev).float()
            for sign in (1.0, -1.0):
                side = sign * self.points[:, 0] > 0
                move = self._ear_move(side, u, v, facing, in_sight, skin, focal_px / float(z.median()))
                if move is not None:
                    u, v, moved = u + move[:, 0], v + move[:, 1], moved | side
            own_ear = moved & self.regions["ears"]
            # An ear is thin and stands off the head: the fades toward outlines and edges would leave
            # little of it. Its own outline is the skin's in the photo (below).
            plain = self._ear_sight(nearest, at, z, cs) * facing.clamp_min(0) ** 2 * ramp
            plain = plain * ((u >= 0) & (u < w) & (v >= 0) & (v < h))
            weight = torch.where(own_ear, plain, weight)
        cell = (v.clamp(0, h - 1) // cs).long() * cols + (u.clamp(0, w - 1) // cs).long()

        photo = torch.from_numpy(np.require(rgb, requirements="W")).to(dev)  # PIL arrays are read-only
        image = photo.permute(2, 0, 1)[None].float() / 255
        ear_weight = torch.zeros_like(weight)
        if "ears" in self.regions:
            # The ears are not among the landmarks: the fitted ear can sit 10 mm or more off the real one, and
            # the photo's ear would slide over it. So the photo gives the ears only their tone and their
            # finest texture (``_ear_skin``); their shape comes from their own hollows.
            ear_weight = weight * self.regions["ears"]
            weight = weight * (~self.regions["ears"] | own_ear)
        hair = torch.zeros_like(u)
        on_lid_edge = None  # lid texels that read the photo's lid edge (below)
        if classes is not None:
            labels = torch.as_tensor(classes, device=dev)
            bad = (labels == BACKGROUND) | (labels == CLOTHES) | (labels == OTHER)
            share = F.avg_pool2d(bad[None, None].float(), cs, ceil_mode=True)
            share = F.pad(share, (0, cols - share.shape[-1], 0, rows - share.shape[-2]))
            away = _ramp((share < 0.5).float(), *cfg.mask_cells)
            pixel = v.long().clamp(0, h - 1), u.long().clamp(0, w - 1)
            label = labels[pixel]
            px_mm = focal_px / float(z.median())  # photo pixels per mm on the head
            if own_ear.any():  # an ear reads skin only, fading out within about 1 mm of its outline
                outline = self._by_ears(skin, u, v, own_ear, 0.5 * px_mm, (0.6, 0.97))
                weight = weight * torch.where(own_ear, outline, _at_cells(away, u, v, cs))
            else:
                weight = weight * _at_cells(away, u, v, cs)
            used = (weight > 0) | (ear_weight > 0) | (plain > 0 if plain is not None else False)
            clean, hair, skin_at = self._ear_labels(labels, label, u, v, px_mm, own_ear, used)
            weight = weight * clean
            self.shown[len(self.colors)] = (labels, away)
            ear_weight = ear_weight * skin_at
            if "scalp" in self.regions:  # skin on the scalp right around the ear is the real ear, off the fit
                off = self.regions["scalp"] & (self.near_ear > 0) & ~moved
                weight = weight * torch.where(off, hair, 1.0)
            if plain is not None:
                weight = self._hair_by_ears(weight, plain, hair)
        # And the real lobe on the neck: a fitted ear is often shorter than the real one, so even where the
        # photo's ear was found its lobe, or the shadow it casts on the neck, lands under the fitted lobe.
        weight = weight * (1 - self.near_ear * self.below_ears)
        if landmarks_px is not None and "eyeballs" in self.regions:
            # The fitted lids never match the real ones: where the eyeball lands on the real lid or lashes,
            # it takes nothing, and is filled from the eye around it instead.
            mask = torch.as_tensor(eye_openings(landmarks_px, rgb.shape), device=dev)
            pixel = v.long().clamp(0, h - 1), u.long().clamp(0, w - 1)
            inside_open = mask[pixel]
            weight = weight * ~(self.regions["eyeballs"] & ~inside_open)
            # Where a lid's rim lands inside the photo's opening it would take the white of the eye, a pale
            # band under the eyeball. It reads the photo's own lid instead: the nearest pixel outside.
            wide = eye_openings(landmarks_px, rgb.shape, -2)
            rows, cols = np.nonzero(wide)
            hit = self.lid_rims & torch.as_tensor(wide, device=dev)[pixel]
            if len(rows) and hit.any():
                top, left = max(rows.min() - 4, 0), max(cols.min() - 4, 0)
                part = wide[top : rows.max() + 5, left : cols.max() + 5]
                # Smoothly: the nearest pixel jumps from one photo pixel to the next, and a small photo's
                # pixels are a mm wide on the head, so the rim came out in stair steps.
                near = distance_transform_edt(part, return_distances=False, return_indices=True)
                near = [gaussian_filter(x.astype(float), 2.0) for x in near]
                at = np.stack([(v[hit] - top).cpu().numpy() - 0.5, (u[hit] - left).cpu().numpy() - 0.5])
                lid_row, lid_col = (map_coordinates(x, at, order=1, mode="nearest") for x in near)
                v[hit] = torch.as_tensor(lid_row + top, dtype=v.dtype, device=dev) + 0.5
                u[hit] = torch.as_tensor(lid_col + left, dtype=u.dtype, device=dev) + 0.5
                on_lid_edge = hit
            if (
                self.eye_view is None and len(landmarks_px) >= 478
            ):  # the first photo, the front one, has irises
                landmarks = torch.as_tensor(np.asarray(landmarks_px)[:, :2], dtype=torch.float32, device=dev)
                self.eye_view = {
                    "image": image[0],
                    "open": mask,
                    "rotation": rot,
                    "focal": float(focal_px),
                    "translation": torch.as_tensor(translation, dtype=torch.float32, device=dev),
                    "center": (float(center_px[0]), float(center_px[1])),
                    "landmarks": landmarks,
                }

        grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], 1)[None, :, None]  # pixel edges at -1 and 1
        color = F.grid_sample(image, grid, mode="bilinear", align_corners=False)[0, :, :, 0].T
        if on_lid_edge is not None:  # many texels read the same few edge pixels: softly, or each lash streaks
            soft = _gauss(image, 3.0) / _gauss(torch.ones_like(image[:, :1]), 3.0)
            edge = grid[:, on_lid_edge]
            color[on_lid_edge] = F.grid_sample(soft, edge, mode="bilinear", align_corners=False)[0, :, :, 0].T
        self.colors.append(color)
        self.weights.append(weight)
        self.photos.append(image)
        self.places.append(torch.stack([u, v], 1))
        self.hair.append(hair)
        self.ear_weights.append(ear_weight)
        self.ear_found.append(moved)
        sight = plain * own_ear if plain is not None else torch.zeros_like(weight)
        self.ear_sight.append(sight)
        self.ear_hair.append(sight * hair)
        return float((weight > 0).float().mean())

    def _landmark_shift(self, landmarks_px, rot, translation, focal_px, center_px) -> torch.Tensor:
        """(T, 2) pixels to add to each texel's place in a photo so that the photo's landmarks land on the
        head's. Each landmark the camera sees says how far the photo is off there (its place in the photo
        minus where the fitted head puts it). Those offsets are spread over the closed surface, smoothly
        between the landmarks and fading to nothing ``shift_reach_mm`` beyond the last one."""
        cfg, dev = self.cfg, self.dev
        ids, corners, bary = self.anchors
        marks = torch.as_tensor(np.asarray(landmarks_px)[:, :2], dtype=torch.float32, device=dev)
        keep = ids < len(marks)
        ids, corners, bary = ids[keep], corners[keep], bary[keep]
        vertices = torch.as_tensor(self.vertices, dtype=torch.float32, device=dev)
        normals = torch.as_tensor(self.vertex_normals, dtype=torch.float32, device=dev)
        trans = torch.as_tensor(translation, dtype=torch.float32, device=dev)
        cam = (bary[..., None] * vertices[corners]).sum(1) @ rot.T + trans
        normal = F.normalize((bary[..., None] * normals[corners]).sum(1), dim=1) @ rot.T
        facing = (normal * -F.normalize(cam, dim=1)).sum(1)
        z = cam[:, 2].clamp_min(1e-3)
        place = torch.stack(
            [cam[:, 0] / z * focal_px + center_px[0], cam[:, 1] / z * focal_px + center_px[1]], 1
        )
        off = marks[ids] - place
        limit = cfg.shift_limit_mm * focal_px / z  # a landmark further off than this is a wrong one
        sure = ((facing - cfg.shift_facing[0]) / (cfg.shift_facing[1] - cfg.shift_facing[0])).clamp(0, 1)
        sure = sure * (off.norm(dim=1) < limit)
        n = self.n_vertices
        part = (bary * sure[:, None]).reshape(-1)
        flat = corners.reshape(-1)
        num = torch.zeros(n, 2, device=dev).index_add_(0, flat, part[:, None] * off.repeat_interleave(3, 0))
        den = torch.zeros(n, device=dev).index_add_(0, flat, part)
        share = (cfg.shift_hold * den.clamp(max=1)).double().cpu().numpy()
        mean = (num / den.clamp_min(1e-8)[:, None]).double().cpu().numpy()
        return self._on_texels(self._solve(share, mean, 0.0, cfg.shift_reach_mm))

    def _ear_move(self, side, u, v, facing, in_sight, skin, px_per_mm: float) -> torch.Tensor | None:
        """(T, 2) pixels to add to each texel's place in a photo so that the fitted ear of one ``side`` of
        the head reads the photo's own ear, or None if the photo does not show that ear well. The ears are
        not among the landmarks, and the fitted one sits several mm off the real one and is often smaller.
        The photo's ear is skin with hair or background behind it. So the fitted ear's outline in the photo
        is moved until it is skin inside and not skin in the ring right outside it, where the fitted head
        shows nothing or the scalp (behind and above the ear). ``skin`` is the photo's skin (H, W) as 0 / 1.
        The move is full on the ear and fades out with ``near_ear`` around it."""
        cfg, dev = self.cfg, self.dev
        ear = self.regions["ears"] & side
        shown = ear & in_sight & (facing > 0.15)
        if shown.sum() < max(50, 0.2 * int(ear.sum())) or facing[shown].mean() < 0.4:
            return None
        x, y = u[shown], v[shown]
        middle = torch.stack([x.mean(), y.mean()])
        size = float(max(x.max() - x.min(), y.max() - y.min()))
        step = max(1, int(np.ceil(2.4 * size / 128)))  # the masks are about 128 cells wide
        reach = max(1, int(cfg.ear_reach_mm * px_per_mm / step + 0.5))  # cells
        half = int(0.75 * size / step) + 2
        n = 2 * half + 1

        def cells(which: torch.Tensor) -> torch.Tensor:  # (n, n) 1 where such texels land, holes closed
            col = ((u[which] - middle[0]) / step).round().long() + half
            row = ((v[which] - middle[1]) / step).round().long() + half
            ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
            grid = torch.zeros(n * n, device=dev)
            grid[(row * n + col)[ok]] = 1.0
            grid = F.max_pool2d(grid.view(1, 1, n, n), 5, 1, 2)
            return -F.max_pool2d(-grid, 5, 1, 2)

        on_ear = cells(shown)
        head = cells(in_sight & (facing > 0) & ~self.regions.get("scalp", torch.zeros_like(side)))
        ring = max(2, int(4.0 * px_per_mm / step + 0.5))  # 4 mm around the ear
        outside = (F.max_pool2d(on_ear, 2 * ring + 1, 1, ring) - head).clamp_min(0)
        if on_ear.sum() < 30 or outside.sum() < 10:
            return None
        # The photo's skin on the same cells, with room for the search around.
        h, w = skin.shape
        pad = half + reach
        at = torch.arange(-pad, pad + 1, device=dev) * step
        grid = torch.stack(
            [
                ((middle[0] + at)[None, :].expand(len(at), -1) + 0.5) / w * 2 - 1,
                ((middle[1] + at)[:, None].expand(-1, len(at)) + 0.5) / h * 2 - 1,
            ],
            -1,
        )[None]
        coarse = F.avg_pool2d(skin[None, None], step, 1, step // 2) if step > 1 else skin[None, None]
        shown_skin = F.grid_sample(coarse, grid, mode="bilinear", align_corners=False)
        kernel = on_ear / on_ear.sum() - outside / outside.sum()
        score = F.conv2d(shown_skin, kernel)[0, 0]  # (2 reach + 1, 2 reach + 1): one per move
        far = (torch.arange(-reach, reach + 1, device=dev) / reach) ** 2
        score = score - 0.05 * (far[:, None] + far[None, :])
        if float(score.max()) < cfg.ear_sure:
            return None
        row, col = divmod(int(score.argmax()), 2 * reach + 1)
        move = torch.tensor([(col - reach) * step, (row - reach) * step], device=dev, dtype=torch.float32)
        return move[None] * (self.near_ear * side)[:, None]

    def _ear_labels(self, labels, label, u, v, px_mm: float, own_ear, used) -> tuple[torch.Tensor, ...]:
        """(T,) each: how clear a texel's place in the photo is of background, clothes and accessories,
        how much it is hair, and how much skin. Pixel by pixel (``label``: the label at each place), but on
        and around the ears (``near_ear``) read softly between the pixels (``_soft_mask``): a small photo's
        pixels are several texels each there, and their edges came out as stair steps on the ear, the neck
        under it and the scalp above it. The ear that reads the photo's own ear (``own_ear``) is kept clear
        by the skin's outline instead. Only the texels ``used`` (that take any weight) are read softly."""
        bad = (labels == BACKGROUND) | (labels == CLOTHES) | (labels == OTHER)
        clean = (~((label == BACKGROUND) | (label == CLOTHES) | (label == OTHER))).float()
        hair, skin = (label == HAIR).float(), ((label == FACE_SKIN) | (label == BODY_SKIN)).float()
        near = (self.near_ear > 0) & used
        if near.any():
            sigma = 0.3 * px_mm
            clean = torch.where(near, self._by_ears(~bad, u, v, near, sigma, (0.5, 0.9)), clean)
            hair = torch.where(near, self._by_ears(labels == HAIR, u, v, near, sigma, (0.1, 0.9)), hair)
            skin_px = (labels == FACE_SKIN) | (labels == BODY_SKIN)
            skin = torch.where(near, self._by_ears(skin_px, u, v, near, sigma, (0.5, 0.9)), skin)
        return torch.where(own_ear, 1.0, clean), hair, skin

    def _by_ears(self, mask, u, v, which, sigma_px: float, ramp) -> torch.Tensor:
        """(T,) ``_soft_mask`` of a photo mask at the texels ``which``, one side of the head at a time, so
        that only the photo around each ear is blurred; 0 elsewhere."""
        out = torch.zeros_like(u)
        for sign in (1.0, -1.0):
            these = which & (sign * self.points[:, 0] > 0)
            if these.any():
                out[these] = _soft_mask(mask, u[these], v[these], sigma_px, ramp)
        return out

    def _hair_by_ears(self, weight: torch.Tensor, plain: torch.Tensor, hair: torch.Tensor) -> torch.Tensor:
        """(T,) ``weight`` with the photo's hair right around the ears taken in. In a photo the head beside
        an ear lies close behind a nearer surface, the ear, and the fade toward such edges left it unseen:
        it was filled as skin, a pale patch between the ear and the hair. Where the photo shows hair there
        (``hair``, 0..1), it is read as plainly as the ear itself (``plain``)."""
        around = (self.near_ear > 0) & ~self.regions["ears"]
        return torch.where(around, torch.maximum(weight, plain * hair), weight)

    def _ear_detail(self, colors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """(V, T, 3) ``colors`` with the fine detail (below 1.5 mm) of each photo's own ear softly limited to
        ``ear_detail``. A skin's pores stay; what stands out far more is not the ear's skin: hair strands
        across it, the shine on its rim, stubble behind it. Its folds, a few mm wide, are coarser."""
        limit = self.cfg.ear_detail
        if "ears" not in self.regions or limit <= 0 or not self.ear_found:
            return colors
        out = colors.clone()
        for i, found in enumerate(self.ear_found):
            own = found & self.regions["ears"]
            if own.any():
                low = self._low(colors[i], weights[i] * own)
                fine = limit * torch.tanh((colors[i] - low) / limit)
                out[i] = torch.where(own[:, None], (low + fine).clamp(0, 1), colors[i])
        return out

    def _ear_samples(self) -> torch.Tensor:
        """(V, T) the weights of each photo's skin on the fitted ears, for their tone and finest texture. An
        ear that some photos showed (``_ear_move`` found it there) takes them from those photos only: the
        others see it edge on from in front, where the fitted ear lands on the sideburn or the hair beside
        the real one, and gave the ear's rim a strip of stubble."""
        weights, found = torch.stack(self.ear_weights), torch.stack(self.ear_found)
        return torch.where(found.any(0) & ~found, 0.0, weights)

    def _ear_exposure(self, colors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """(V, T, 3) ``colors`` with each photo's light on and around the ears matched to the others' where
        they overlap there: a smooth gain per channel (over about 12 mm), half of the way, at most
        ``ear_gain`` either way. Each photo's exposure is matched to the front one's on the face, but the
        ears are seen by the side photos, whose light there differs, and where one photo's part of an ear
        met another's they met at a line."""
        near = self.near_ear
        if not bool((near > 0).any()) or len(colors) < 2:
            return colors
        sigma, (low, high) = 8 * self.cfg.smooth_texels, self.cfg.ear_gain
        total = weights.sum(0)
        out = colors.clone()
        for i in range(len(colors)):
            others = total - weights[i]
            both = weights[i].clamp(max=1) * others.clamp(max=1) * near
            if float((both > 0).float().sum()) < 2000:
                continue
            reference = (
                (weights[:, :, None] * colors).sum(0) - weights[i, :, None] * colors[i]
            ) / others.clamp_min(1e-8)[:, None]
            mine, theirs = self._low(colors[i], both, sigma), self._low(reference, both, sigma)
            share = self._low(both[:, None], torch.ones_like(both), sigma)[:, 0]
            reach = (share / 0.1).clamp(0, 1)  # none far from any overlap
            gain = (theirs / mine.clamp_min(0.02)).clamp(low, high).sqrt()
            out[i] = (colors[i] * (1 + (near * reach)[:, None] * (gain - 1))).clamp(0, 1)
        return out

    def _ear_feather(self, weights: torch.Tensor) -> torch.Tensor:
        """(V, T) ``weights`` with each photo's part on and around the ears fading in from its edge over
        about 2 * ``ear_fade_texels``. Where one photo's part ends, at the outline of the real ear in it or
        at a fold it hides, its weight fell from full to nothing between two texels, along a line as ragged
        as the photo's pixels and the depth cells: a sawtooth seam where its colors met another photo's or
        the fill."""
        near = self.near_ear
        if not bool((near > 0).any()):
            return weights
        ones, out = torch.ones_like(near), weights.clone()
        for i in range(len(weights)):
            support = (weights[i] > 0).float()
            if bool(support.any()):
                inner = self._low(support[:, None], ones, self.cfg.ear_fade_texels)[:, 0]
                out[i] = weights[i] * (1 - near * (1 - (2 * inner - 1).clamp(0, 1)))
        return out

    def _ear_hair(self, seen: torch.Tensor) -> torch.Tensor:
        """(T,) 0..1 where the part of an ear no photo shows as skin is hair: where the photos that found
        that ear show hair, as a share over about 3 mm (``ear_hair``: the shares from none to all), from 0.5
        to 1 mm off what they do show (``seen``), so that the edge the photos' ear ends in stays skin. The
        fitted ear is often larger than the real one, and the top of its helix stood as a pale flap of skin
        in the hair the photos show there."""
        if not self.ear_sight or "ears" not in self.regions:
            return torch.zeros_like(self.near_ear)
        sight, hair = torch.stack(self.ear_sight).sum(0), torch.stack(self.ear_hair).sum(0)
        if not bool((sight > 0).any()):
            return torch.zeros_like(sight)
        sigma = self.cfg.ear_blend_texels
        share = (hair / sight.clamp_min(1e-6)).clamp(0, 1)
        share = self._low(share[:, None], sight, 2 * sigma)[:, 0]
        low, high = self.cfg.ear_hair
        share = ((share - low) / (high - low)).clamp(0, 1)
        ears = self.regions["ears"].float()  # the ear's own skin in the photos, not the hair seen beside it
        close = self._low((seen * ears)[:, None], torch.ones_like(seen), self.cfg.ear_fade_texels)[:, 0]
        off = (1 - close / 0.1).clamp(0, 1)
        return share * share * (3 - 2 * share) * off * ears

    def _ear_seam(self, seen: torch.Tensor) -> torch.Tensor:
        """(T,) ``seen`` on and around the ears fading in from its edge over about 1 mm. Where the photos'
        rim of an ear met the filled one, its light front met a darker band in a sawtooth line, texel by
        texel. The fill takes the photos' colors next to it (``_ear_tint``)."""
        near = self.near_ear
        if not bool((near > 0).any()):
            return seen
        inner = self._low(seen[:, None], torch.ones_like(seen), self.cfg.ear_fade_texels)[:, 0]
        return seen + near * (torch.minimum(seen, (2 * inner - 1).clamp(0, 1)) - seen)

    def _ear_tint(self, color: torch.Tensor, seen: torch.Tensor, skin: torch.Tensor, shade: torch.Tensor):
        """(T, 3) the skin filled on and around the ears with the colors the photos show next to it carried
        on into it: their difference from it, whatever they show there (the ear's skin, the neck, or the
        hair around the ear's back), fading over about 6 mm. The ear's fill is one tone lit by its folds,
        and where it met the photos' ear, or the hair or the neck around the ear, it met them at a line."""
        near = self.near_ear
        if not bool((near > 0).any()):
            return skin
        sigma, ones = self.cfg.ear_blend_texels, torch.ones_like(seen)
        offset = self._low(color - skin * shade[:, None], seen, 2 * sigma)
        share = self._low(seen[:, None], ones, 2 * sigma)[:, 0]
        reach = near * (2 * share).clamp(0, 1)
        return skin + reach[:, None] * offset / shade[:, None].clamp_min(0.3)

    def _ear_sight(self, nearest, at, depth, cell_px: int) -> torch.Tensor:
        """(T,) 0..1 how well the photo sees each ear texel's point, soft at the parts it hides. The nearest
        depth around (``nearest``, cells of ``cell_px``) is read between the cells' centers at the texel's
        place ``at`` (u, v), and a point fades from seen to hidden over 2 mm around ``depth_tolerance_mm``
        behind it. Read cell by cell, a hidden fold's edge was a staircase of the cells, a mm wide each."""
        near = _min_pool(nearest)
        near = torch.where(torch.isfinite(near), near, torch.full_like(near, 1e4))  # nothing there
        front = _at_cells(near, at[0], at[1], cell_px)
        sight = ((front + self.cfg.depth_tolerance_mm - depth) / 2 + 0.5).clamp(0, 1)
        clear = self._low(sight[:, None], torch.ones_like(sight))[:, 0]
        return (2 * clear - 1).clamp(0, 1) * sight

    def _clear_of_edges(self, nearest, cell, depth, slack) -> torch.Tensor:
        """0 where a nearer part of the head hides the point (the nearest depth in the 3 x 3 cells around),
        rising to 1 away from any much nearer surface and from the head's outline in the photo. ``slack``
        (N,) mm: how much deeper the point's own surface is one cell further on, by its slope. A point and
        the nearest one within a radius of r cells can be r + 1 cells apart."""
        cfg = self.cfg
        near = _min_pool(nearest)
        visible = (depth <= near.view(-1)[cell] + cfg.depth_tolerance_mm + 2 * slack).float()
        clear = torch.zeros_like(depth)
        for radius in range(1, cfg.edge_cells + 1):  # 1, 2, ... cells: still no surface much nearer?
            own = (radius + 1) * slack
            clear += (near.view(-1)[cell] > depth - cfg.edge_jump_mm - own).float()
            near = _min_pool(near)
        outline = _ramp(torch.isfinite(nearest).float(), *cfg.outline_cells).view(-1)[cell]
        return visible * clear / cfg.edge_cells * outline

    def finish(self) -> np.ndarray:
        """The (size, size, 3) uint8 texture."""
        cfg = self.cfg
        colors = torch.stack(self.colors)  # (V, T, 3); the first photo is the front one
        weights = torch.stack(self.weights)  # (V, T)
        for i in range(1, len(colors)):  # a photo that shows something else than the ones before it
            agreement = self._agreement(i, colors, weights)
            if agreement is not None and agreement < cfg.view_agrees:
                weights[i] = 0
                self.ear_weights[i] = torch.zeros_like(self.ear_weights[i])
                self.ear_sight[i] = self.ear_hair[i] = torch.zeros_like(self.ear_sight[i])
        if cfg.match_views:
            for i in range(1, len(colors)):  # line each photo up with the ones before it
                colors[i] = self._lined_up(i, colors, weights)
        for i in range(1, len(colors)):  # match each photo's exposure to the first on what both see well
            both = (weights[0] > cfg.match_weight) & (weights[i] > cfg.match_weight)
            if both.sum() > 1000:
                ratio = colors[0][both].median(0).values / colors[i][both].median(0).values.clamp_min(1e-3)
                colors[i] = (colors[i] * ratio.clamp(*cfg.gain_limits)).clamp(0, 1)
        front = weights[0] > 0
        if "eyeballs" in self.regions:  # each photo has its own reflections on the eyes: the front one only
            weights[1:, self.regions["eyeballs"] & front] = 0
        colors = self._ear_exposure(colors, weights)
        weights = self._ear_feather(weights)
        detail = weights.clone()
        if "eyes" in self.regions:  # the lids' and lashes' detail from the front photo too
            # Softly: the region ends along mesh triangles, and a hard switch there between the front
            # photo's detail and another's is a row of saw teeth wherever the two photos differ.
            detail[1:] *= 1 - self.near_eyes * (weights[0] / cfg.full_weight).clamp(0, 1)
        total = weights.sum(0)
        hair = (weights * torch.stack(self.hair)).sum(0) / total.clamp_min(1e-8)
        seen = (total / cfg.full_weight).clamp(0, 1)

        colors = self._ear_detail(colors, weights)
        color = self._two_bands(colors, weights, detail)
        if "eyeballs" in self.regions:
            color = self._without_reflections(color, self.regions["eyeballs"] & (total > 0))
        ear_weights = self._ear_samples()
        ear_known = ear_weights.sum(0)
        ear_color = (ear_weights[..., None] * colors).sum(0) / ear_known.clamp_min(1e-8)[:, None]
        ear = (ear_color, (ear_known / cfg.full_weight).clamp(0, 1), self._ear_hair(seen))
        out = self._with_fill(color, seen, hair, ear)
        out = self._nose_underside(out, seen)
        if "eyeballs" in self.regions:  # what the lids hide: the iris and the white around, carried on
            eyeballs = self.regions["eyeballs"]
            known = self._image((seen * eyeballs)[:, None])
            filled = self._at_texels(push_pull(self._image(color), known))
            blend = seen[:, None] * color + (1 - seen[:, None]) * filled
            out = torch.where(eyeballs[:, None], blend, out)
            if self.eye_view is not None:
                out = self._built_eyes(out)
        return (self._padded(out).clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()

    def _agreement(self, i: int, colors: torch.Tensor, weights: torch.Tensor) -> float | None:
        """How well photo ``i`` agrees with the photos before it: the correlation of their brightness
        between 1.5 and 12 mm (the light on a photo from below is another, so nothing coarser) on the
        texels both see well, or ``None`` when those are too few to tell. A slot photo gives 0.65 to 0.9
        and a photo from below, posed without landmarks, 0.25; a camera that is off gives -0.1: the wall,
        a throat or a collar where the others show the face."""
        cfg = self.cfg
        before = weights[:i].sum(0)
        both = (before > cfg.match_weight) & (weights[i] > cfg.match_weight)
        if both.sum() < 5000:
            return None
        luma = torch.tensor(LUMA, device=self.dev)[:, None]
        reference = (weights[:i, :, None] * colors[:i]).sum(0) / before.clamp_min(1e-8)[:, None]
        bands = []
        for color in (reference, colors[i]):
            grey, seen = color @ luma, both.float()
            bands.append((self._low(grey, seen) - self._low(grey, seen, 8 * cfg.smooth_texels))[both, 0])
        return float(torch.corrcoef(torch.stack(bands))[0, 1])

    def _lined_up(self, i: int, colors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """(T, 3) the colors of photo ``i``, read where it shows what the photos before it show.

        The fitted head is never the real one: a nose a few mm smaller than the real nose puts the side
        photo's nostril wing onto the cheek, a few mm from where the front photo puts it. On the texels that
        photo ``i`` and the earlier ones both see, an optical flow in the UV map (on the fine detail, so
        the light may differ) finds how far the photo is off. Only flow that the way back confirms counts.
        It is turned into pixels of the photo and spread over the surface like the landmarks' offsets."""
        import cv2

        cfg, size = self.cfg, self.texels.size
        before = weights[:i].sum(0)
        reference = (weights[:i, :, None] * colors[:i]).sum(0) / before.clamp_min(1e-8)[:, None]
        both = (before > cfg.match_seen) & (weights[i] > cfg.match_seen)
        if size < 256 or both.sum() < 5000:
            return colors[i]
        step = 2 if size >= 1024 else 1
        luma = torch.tensor(LUMA, device=self.dev)[:, None]
        mask = F.avg_pool2d(self._image(both.float()[:, None])[None], step)
        mask = (mask > 0.99).float()

        def fine(color: torch.Tensor) -> np.ndarray:  # the detail between 1 and 6 texels, evened out, 8 bit
            grey = F.avg_pool2d(self._image(color @ luma)[None], step) * mask
            near = _gauss(mask, cfg.match_band).clamp_min(1e-6)
            high = (
                _gauss(grey, 1.0) / _gauss(mask, 1.0).clamp_min(1e-6) - _gauss(grey, cfg.match_band) / near
            ) * mask
            spread = (_gauss(high**2, 2 * cfg.match_band) / near).sqrt().clamp_min(0.004)
            return ((high / spread / 3).clamp(-1, 1) * 127 + 128)[0, 0].byte().cpu().numpy()

        first, second = fine(reference), fine(colors[i])
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        there = torch.as_tensor(dis.calc(first, second, None), device=self.dev).permute(2, 0, 1)  # (2, s, s)
        back = torch.as_tensor(dis.calc(second, first, None), device=self.dev).permute(2, 0, 1)
        s = size // step
        rows, cols = torch.meshgrid(
            torch.arange(s, device=self.dev), torch.arange(s, device=self.dev), indexing="ij"
        )
        grid = torch.stack([(cols + there[0] + 0.5) / s * 2 - 1, (rows + there[1] + 0.5) / s * 2 - 1], -1)[
            None
        ]
        returned = F.grid_sample(back[None], grid, mode="bilinear", align_corners=False)[0]
        error = (there + returned).norm(dim=0)
        inside = F.grid_sample(mask, grid, mode="bilinear", align_corners=False)[0, 0]
        sure = (
            (error < cfg.match_error)
            & (inside > 0.99)
            & (mask[0, 0] > 0)
            & (there.norm(dim=0) < cfg.match_limit / step)
        )
        flow = F.interpolate((there * step)[None], scale_factor=step, mode="bilinear", align_corners=False)[0]
        sure = F.interpolate(sure.float()[None, None], scale_factor=step, mode="nearest")[0]
        flow, sure = self._at_texels(flow), self._at_texels(sure)[:, 0] * both  # (T, 2) texels, (T,)

        # Where the photo shows the matching texel: the map of places, read at the moved texel.
        place = self.places[i]
        cover = self._image(torch.ones_like(place[:, :1]))
        places = push_pull(self._image(place), cover)
        row, col = self.index // size, self.index % size
        moved = torch.stack(
            [(col + flow[:, 0] + 0.5) / size * 2 - 1, (row + flow[:, 1] + 0.5) / size * 2 - 1], 1
        )
        target = F.grid_sample(places[None], moved[None, :, None], mode="bilinear", align_corners=False)[
            0, :, :, 0
        ].T
        offset = self._mesh_fill(target - place, sure, 0.0, cfg.shift_reach_mm)
        if i in self.nose_held:  # the nostrils' match holds: the flow here is read off other surfaces
            offset = offset * (1 - self.nose_held[i])[:, None]
        old, place = place, place + offset
        self.places[i] = place
        h, w = self.photos[i].shape[-2:]
        weights[i] *= (place[:, 0] >= 0) & (place[:, 0] < w) & (place[:, 1] >= 0) & (place[:, 1] < h)
        if i in self.shown:
            # The move must not carry a texel onto clothes, the background or an accessory, or toward them:
            # the photo's classes are read again at the new place, and the weight only ever goes down.
            labels, away = self.shown[i]

            def clear(at: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                x, y = at[:, 0].clamp(0, w - 1).long(), at[:, 1].clamp(0, h - 1).long()
                label = labels[y, x]
                bad = (label == BACKGROUND) | (label == CLOTHES) | (label == OTHER)
                return _at_cells(away, at[:, 0], at[:, 1], cfg.depth_cell_px) * ~bad, label

            (was, _), (now, label) = clear(old), clear(place)
            weights[i] *= (now / was.clamp_min(1e-3)).clamp(max=1)
            self.hair[i] = (label == HAIR).float()
        grid = torch.stack([place[:, 0] / w * 2 - 1, place[:, 1] / h * 2 - 1], 1)[None, :, None]
        return F.grid_sample(self.photos[i], grid, mode="bilinear", align_corners=False)[0, :, :, 0].T

    def _built_eyes(self, out: torch.Tensor) -> torch.Tensor:
        """Each eyeball from the front photo's own eye, so the fitted lids, which never match the real ones,
        show no lid, lash or corner on it. The camera ray through the iris center (landmark 468 or 473) meets
        the eyeball where the iris sits; the iris radius (the mean distance of its four rim landmarks) sets
        how wide the iris is on the ball. A polar grid around that point reads the photo where it shows each
        point of the ball: the iris keeps its own fibers and pupil, the white its own shade. A cell the
        photo's lid covers, or where the room reflects (brighter than its ring), takes its mirror image
        across the iris, else a smooth fill of the clean cells, shaded like the lids shade it."""
        view, dev = self.eye_view, self.dev
        image, open_, rot, trans = view["image"], view["open"], view["rotation"], view["translation"]
        focal, (cx, cy), marks = view["focal"], view["center"], view["landmarks"]
        h, w = open_.shape
        camera = -(rot.T @ trans)  # the camera center in the head frame
        irises = [(marks[468], (marks[469:473] - marks[468]).norm(dim=1).mean())]
        irises.append((marks[473], (marks[474:478] - marks[473]).norm(dim=1).mean()))
        vertices = torch.as_tensor(self.vertices, dtype=torch.float32, device=dev)
        luma = torch.tensor(LUMA, device=dev)[:, None, None]
        layers = torch.cat([image, _gauss(open_[None, None].float(), 1.5)[0]])
        n, cells = EYE_GRID, torch.arange(EYE_GRID, device=dev)
        rings = (cells + 0.5) / n * EYE_REACH  # in iris radii from the iris center
        turns = (cells + 0.5) / n * 2 * np.pi - np.pi  # from image left, through image down
        mirrors = (n - 1 - cells, (n // 2 - 1 - cells) % n, (cells + n // 2) % n)  # up-down, left-right, both
        out = out.clone()

        found = []
        for sign in (1.0, -1.0):
            ball = torch.as_tensor(self.vertex_regions["eyeballs"] > 0.5, device=dev) & (
                sign * vertices[:, 0] > 0
            )
            texels = self.regions["eyeballs"] & (sign * self.points[:, 0] > 0)
            if ball.sum() < 10 or texels.sum() < 50:
                continue
            middle = vertices[ball].mean(0)
            radius = (vertices[ball] - middle).norm(dim=1).mean()
            seen_at = rot @ middle + trans
            projected = torch.stack(
                [seen_at[0] / seen_at[2] * focal + cx, seen_at[1] / seen_at[2] * focal + cy]
            )
            which = min(range(2), key=lambda k: float((irises[k][0] - projected).norm()))
            toward = self._gaze(which, middle, radius, camera)
            toward = F.normalize(camera - middle, dim=0) if toward is None else toward
            found.append((sign, texels, middle, radius, *irises[which], toward))
        # Both eyes look the same way (the mean of the two): each eye on its own would turn toward the
        # camera, 40 cm away, and the head would squint.
        gaze = F.normalize(sum(eye[-1] for eye in found), dim=0) if found else None
        for sign, texels, middle, radius, center, iris_px, _ in found:
            # The photo is read as the ball seen straight on around the photo's iris center: the fitted
            # ball seldom sits just where the real eye is, and its own projection would squeeze the iris to
            # one side.
            depth = (rot @ (middle + radius * gaze) + trans)[2]
            angle = torch.asin(
                (iris_px * depth / focal / radius).clamp(0.05, 0.95)
            )  # the iris rim off the gaze
            across = rot.T @ torch.tensor([1.0, 0.0, 0.0], device=dev)  # image right, then image down
            e1 = F.normalize(across - (across @ gaze) * gaze, dim=0)
            e2 = torch.linalg.cross(gaze, e1)
            if e2 @ (rot.T @ torch.tensor([0.0, 1.0, 0.0], device=dev)) < 0:
                e2 = -e2

            # The grid's points on the ball, and the photo where it shows them.
            tilt = (rings * angle).clamp(max=1.5)[:, None]
            off = iris_px / angle.sin() * tilt.sin()  # pixels from the iris center
            x, y = center[0] + off * turns.cos()[None], center[1] + off * turns.sin()[None]
            grid = torch.stack([(x + 0.5) / w * 2 - 1, (y + 0.5) / h * 2 - 1], -1)[None]
            got = F.grid_sample(layers[None], grid, mode="bilinear", align_corners=False)[0]
            color, lum = got[:3], (got[:3] * luma).sum(0)
            sure = (got[3] > 0.6) & (rings * angle < 1.5)[:, None]
            # Clean: no reflection (brighter than the ring's darker third), on the white no lash (darker).
            on_ring = torch.where(sure, lum, torch.nan)
            low, mid = on_ring.nanquantile(0.35, dim=1)[:, None], on_ring.nanmedian(dim=1).values[:, None]
            odd = (lum > 1.35 * low + 0.06) | ((rings[:, None] > 1.15) & (lum < 0.6 * mid))
            clean = sure & ~(F.max_pool2d(odd.float()[None, None], 3, 1, 1)[0, 0] > 0)
            if clean.sum() < 0.05 * n * n:  # the eye was shut or turned away: a plain brown eye
                iris, white = (torch.tensor(c, device=dev)[:, None, None] for c in (IRIS, WHITE))
                color = torch.where((rings < 1)[None, :, None], iris, white).expand(3, n, n).clone()
                clean = torch.ones_like(clean)

            # A smooth base, the iris and the white each filled from their own clean cells, and the fine
            # detail on top: the photo's own where clean, the mirror image's across the iris where a lid or
            # reflection was. The turns wrap around, so no seam runs out from the iris.
            inner = _ring_fill(color, clean & (rings < 1.0)[:, None], IRIS)
            outer = _ring_fill(color, clean & (rings >= 1.05)[:, None], WHITE)
            mix = ((rings - 0.95) / 0.15).clamp(0, 1)[None, :, None]
            base = (1 - mix) * inner + mix * outer
            detail, have = (color - base) * clean, clean | (rings >= 1.1)[:, None]  # the white: no copies
            # On the white the detail fades toward the clean cells' border: that border is the photo's own
            # lid edge, and it drew its outline, a wedge at each corner, on the white the fitted lids show.
            inside = -F.max_pool2d(-clean.float()[None, None], 9, 1, 4)
            detail = detail * torch.where((rings >= 1.1)[:, None], _gauss(inside, 2.0)[0, 0], 1.0)
            for order in mirrors:
                take = ~have & clean[:, order]
                detail[:, take] = (color - base)[:, :, order][:, take]
                have |= take
            # The photo's eye is shaded by its own lids, which are not the fitted ones. So the smooth colors
            # are evened out: the iris takes one color per ring, the white the color of its brightest part
            # everywhere. The fitted lids shade it again below. Next to the iris' rim the detail fades: there
            # it is mostly the rim itself, a little off.
            rim = ((rings - 1.0).abs() / 0.15).clamp(0, 1)[None, :, None]
            even = (1 - mix) * _ring_profile(color, clean & (rings < 1.0)[:, None], inner) + mix * _white(
                color, clean & ((rings > 1.15) & (rings < 2.5))[:, None], outer
            )
            eye = even + detail * rim
            pupil = ((0.42 - rings) / 0.14).clamp(0, 1)[None, :, None]  # darker toward the iris center
            eye = (1 - 0.5 * pupil) * eye + 0.5 * pupil * torch.tensor(PUPIL, device=dev)[:, None, None]
            if self.cfg.catchlight > 0:  # one small soft light on the upper iris, the same on both eyes
                spot_x, spot_y = (
                    rings[:, None] * turns.cos()[None] + 0.3,
                    rings[:, None] * turns.sin()[None] + 0.38,
                )
                glow = self.cfg.catchlight * torch.exp(-(spot_x**2 + spot_y**2) / (2 * 0.11**2))
                eye = eye + glow[None] * (1 - eye)

            # Each texel reads the grid at its ring and turn.
            point = F.normalize(self.points[texels] - middle, dim=1)
            ring = torch.acos((point @ gaze).clamp(-1, 1)) / angle
            turn = torch.atan2(point @ e2, point @ e1)
            around = torch.cat(
                [eye[:, :, -1:], eye, eye[:, :, :1]], 2
            )  # the turns wrap: no seam at image left
            where = torch.stack([turn / np.pi * n / (n + 2), ring / EYE_REACH * 2 - 1], 1)[None, :, None]
            read = F.grid_sample(
                around[None], where, mode="bilinear", padding_mode="border", align_corners=False
            )
            out[texels] = read[0, :, :, 0].T
            lids = self.regions["eyes"] & ~self.regions["eyeballs"] & (sign * self.points[:, 0] > 0)
            if self.cfg.lid_shade and lids.sum() > 50:
                white = ((ring - 1.0) / 0.3).clamp(0, 1)  # 1 on the white, 0 on the iris
                self._shade_under_lids(out, texels, lids, middle, gaze, e1, e2, white)
        return out

    def _gaze(self, which: int, middle: torch.Tensor, radius: torch.Tensor, camera: torch.Tensor):
        """(3,) where one eye looks, or None without the landmarks on the head. The photo shows where the iris
        sits in the eye's opening: how far along the line between the two corners, and how far between the
        lower and the upper lid. The iris goes to the same place in the fitted head's own opening (the same
        four landmarks on the head, seen by the front camera), so it never ends up in a corner of it. The
        ray from the camera through that place meets the eyeball where the iris sits. ``which``: 0 is the
        eye of iris landmark 468, 1 that of 473."""
        if self.anchors is None:
            return None
        view = self.eye_view
        rot, trans, focal, (cx, cy), marks = (
            view[k] for k in ("rotation", "translation", "focal", "center", "landmarks")
        )
        ids, corners, bary = self.anchors
        wanted = EYE_FRAMES[which]
        rows = [torch.nonzero(ids == i)[:, 0] for i in wanted]
        if any(len(r) == 0 for r in rows):
            return None
        rows = torch.cat([r[:1] for r in rows])
        vertices = torch.as_tensor(self.vertices, dtype=torch.float32, device=self.dev)
        cam = (bary[rows, :, None] * vertices[corners[rows]]).sum(1) @ rot.T + trans
        on_head = torch.stack([cam[:, 0] / cam[:, 2] * focal + cx, cam[:, 1] / cam[:, 2] * focal + cy], 1)
        in_photo = marks[list(wanted)]

        def frame(points: torch.Tensor):  # the first corner, the line to the other, and across it
            along = points[1] - points[0]
            across = torch.stack([-along[1], along[0]]) / along.norm()
            return points[0], along, across

        start, along, across = frame(in_photo)
        iris = marks[468 + 5 * which] - start
        share = iris @ along / (along @ along)
        low, high = (in_photo[3] - start) @ across, (in_photo[2] - start) @ across
        height = ((iris @ across - low) / (high - low + 1e-6)).clamp(0.2, 0.8)
        start, along, across = frame(on_head)
        low, high = (on_head[3] - start) @ across, (on_head[2] - start) @ across
        pixel = start + share.clamp(0.2, 0.8) * along + (low + height * (high - low)) * across
        ray = F.normalize(
            rot.T @ torch.stack([(pixel[0] - cx) / focal, (pixel[1] - cy) / focal, pixel.new_ones(())]), dim=0
        )
        back = camera - middle  # the ray meets the ball where |camera + t ray - middle| = radius
        b = ray @ back
        inside = b * b - (back @ back - radius * radius)
        if inside <= 0:
            return None
        return F.normalize(back + (-b - inside.sqrt()) * ray, dim=0)

    def _shade_under_lids(self, out, ball, lids, middle, gaze, e1, e2, white=None) -> None:
        """Shade one eye (in place) by where the fitted lids are, so the built eyeball sits in them and is not
        pasted on. Seen along the gaze, the lids leave an opening on the ball. On the ball: a soft shadow
        under the upper lid, deeper toward the corners; a thin dark wet line right at the upper lid; a
        fainter shadow at the lower lid; pink toward the corners and the lower rim. On the lids: the lash
        line along the upper edge and the dim wet margin along the lower one, so color does not jump at
        the edge. All of it per texel, from distances on a 0.2 mm grid: it follows whatever lids the fit
        gives. With ``white`` (per ball texel: 1 on the white, 0 on the iris) the white is lifted back to
        the photo's own brightness after the shading."""
        import cv2

        dev, cell, half = self.dev, 0.2, 110  # 0.2 mm cells, 22 mm each way from the ball's middle
        n = 2 * half

        def placed(which: torch.Tensor):
            off = self.points[which] - middle
            x, y, depth = off @ e1 / cell + half, off @ e2 / cell + half, off @ gaze
            inside = (x >= 0) & (x < n) & (y >= 0) & (y < n)
            return x, y, depth, inside

        def nearest(
            x, y, depth, inside
        ) -> torch.Tensor:  # (n, n) the depth nearest to the camera, -inf if none
            flat = (y.long() * n + x.long())[inside]
            grid = torch.full((n * n,), float("-inf"), device=dev).scatter_reduce(
                0, flat, depth[inside], "amax"
            )
            return F.max_pool2d(grid.view(1, 1, n, n), 3, 1, 1)[0, 0]  # close the gaps between texels

        ball_at, lid_at = placed(ball), placed(lids)
        ball_depth, lid_depth = nearest(*ball_at), nearest(*lid_at)
        opening = (torch.isfinite(ball_depth) & ~(lid_depth > ball_depth - 0.3)).cpu().numpy()
        opening = cv2.morphologyEx(opening.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(opening)
        if count < 2:
            return
        opening = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        rows, cols = np.nonzero(opening)
        if len(cols) < 50 or cols.max() - cols.min() < 10:
            return
        left, right = cols.min(), cols.max()
        corners = [(c, rows[cols == c].mean()) for c in (left, right)]
        grid_y, grid_x = np.mgrid[0:n, 0:n]
        slope = (corners[1][1] - corners[0][1]) / (right - left)
        above = grid_y < corners[0][1] + slope * (grid_x - left)  # image up is smaller y

        def far_from(blockers: np.ndarray) -> np.ndarray:  # mm to the nearest blocker cell
            return cv2.distanceTransform((~blockers).astype(np.uint8), cv2.DIST_L2, 5) * cell

        to_corner = np.minimum(*(np.hypot(grid_x - c, grid_y - r) for c, r in corners)) * cell
        maps = np.stack(
            [far_from(~opening & above), far_from(~opening & ~above), to_corner, far_from(opening), above]
        )
        maps = _gauss(torch.as_tensor(maps, dtype=torch.float32, device=dev)[None], 1.0)

        def read(x, y, inside) -> torch.Tensor:  # (5, N) the maps at texel places
            grid = torch.stack([x / n * 2 - 1, y / n * 2 - 1], 1)[None, :, None]
            got = F.grid_sample(maps, grid, mode="bilinear", padding_mode="border", align_corners=False)
            return got[0, :, :, 0]

        cfg = self.cfg
        pink = torch.tensor(cfg.eye_pink, device=dev)
        upper, lower, corner, hidden, _ = read(ball_at[0], ball_at[1], ball_at[3])
        near_corner = torch.exp(-corner / 4.0)
        shadow = cfg.lid_shadow * (1 + 0.6 * near_corner) * torch.exp(-upper / cfg.lid_shadow_mm)
        shadow = 1 - shadow.clamp(max=0.85)
        shadow = shadow * (1 - 0.6 * torch.exp(-((upper / 0.5) ** 2)))  # the lashes' line under the upper lid
        shadow = shadow * (1 - cfg.lid_contact * torch.exp(-lower / 0.8))
        # All of that belongs to the opening's edge. The lids do not lie on the ball, and from below or from
        # the side one sees under them: further in, the ball is its own white again, a little dimmer.
        at_edge = torch.exp(-((hidden / cfg.lid_shadow_mm) ** 2))
        shadow = at_edge * shadow + (1 - at_edge) * cfg.hidden_shade
        color = out[ball]
        tint = (0.45 * torch.exp(-corner / 2.5) + 0.15 * torch.exp(-lower / 0.5)).clamp(max=0.7) * at_edge
        brightness = color.mean(1, keepdim=True)
        color = (1 - tint[:, None]) * color + tint[:, None] * pink * brightness / pink.mean()
        shaded = color * shadow[:, None]
        # The white was read at the photo's brightest white, and the shades above grey nearly all of what
        # the lids leave open of it. It is lifted until its middle is that white again: the shades stay,
        # as a difference between its parts.
        white = torch.zeros_like(upper) if white is None else white  # (N,) 1 on the white, 0 on the iris
        open_white = (white > 0.99) & (upper > 0.4) & (lower > 0.4) & (ball_at[2] > 0)
        if open_white.sum() > 50:
            luma = torch.tensor(LUMA, device=dev)
            lift = (out[ball][open_white] @ luma).median() / (shaded[open_white] @ luma).median()
            shaded = shaded * (1 + (lift.clamp(1, cfg.white_lift) - 1) * white[:, None])
        out[ball] = shaded

        _, _, _, edge, is_upper = read(lid_at[0], lid_at[1], lid_at[3])
        near = torch.exp(-((edge / 0.6) ** 2)) * lid_at[3]
        color = out[lids]
        lash = color * (1 - 0.6 * near[:, None])  # the lash line along the upper lid's edge
        # The lower lid's margin. The fitted lid lies flat on the ball there, a strip facing the viewer, and
        # the photo's own wet rim would spread over all of it: a pale band that a light makes shine like a
        # layer on the eye. It is painted as what it is, a dim wet pink crease: the lid skin's own color from
        # below the lashes, darkest against the eyeball and never brighter than that skin.
        below = (is_upper < 0.5) & lid_at[3]
        skin = below & (edge > 1.3 * cfg.lid_margin_mm) & (edge < 3.0 * cfg.lid_margin_mm)
        if skin.sum() > 50:
            tone = color[skin].median(0).values
            radius = (self.points[ball] - middle).norm(dim=1).mean()
            off_ball = (self.points[lids] - middle).norm(dim=1) - radius
            along = (edge / cfg.lid_margin_mm).clamp(0, 1)
            band = (1 - ((off_ball - 0.8) / 1.0).clamp(0, 1)) * (
                1 - (edge / cfg.lid_margin_mm - 1).clamp(0, 1)
            )
            level = cfg.lid_margin_dark + (0.9 - cfg.lid_margin_dark) * along
            wet = tone * level[:, None] ** torch.tensor([1.0, 1.35, 1.3], device=dev)  # darker is redder
            band = (band * below)[:, None]
            color = (1 - band) * color + band * wet
        water = color
        out[lids] = torch.where((is_upper > 0.5)[:, None], lash, water)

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

    def _strands(self, color, sample: torch.Tensor, hairy: torch.Tensor, tone: torch.Tensor) -> tuple:
        """(T, 3) the detail of the hair no photo saw, as a factor on its color: strands, bundles and locks
        (``strand_detail``), as strong and in the colors of the well-seen hair (``sample``): its fine detail
        (below 1.5 mm) for the strands, its lighter and darker patches (1.5 to 12 mm) for the locks. Without
        seen hair, a tenth and a twelfth of the hair's ``tone``. And (T,) ``hairy`` with its edge made ragged
        by the strands."""
        from noseme_ml.texture.strands import strand_detail

        out = torch.ones_like(color)
        where = hairy > 0.01
        if where.sum() < 10:
            return out, hairy
        fine_tone, lock_tone = 0.1 * tone, 0.08 * tone
        cfg = self.cfg
        if sample.sum() > 1000:
            luma = torch.tensor(LUMA, device=self.dev)
            low = self._low(color, sample.float())
            wide = self._low(color, sample.float(), 8 * self.cfg.smooth_texels)
            tones = []
            for band in ((color - low)[sample], (low - wide)[sample]):
                grey = band @ luma
                tones.append((band * grey[:, None]).mean(0) / grey.std().clamp_min(1e-4))
            fine_tone, lock_tone = tones
        scalp = self.vertex_regions.get("scalp")
        middle = (
            self.vertices[scalp > 0.5].mean(0) if scalp is not None and scalp.any() else self.vertices.mean(0)
        )
        middle = torch.as_tensor(middle, dtype=torch.float32, device=self.dev)
        ids = torch.nonzero(where)[:, 0]
        beside = ids[1:][self.index[ids[1:]] - self.index[ids[:-1]] == 1]  # texels with a left neighbor
        texel_mm = (
            float((self.points[beside] - self.points[beside - 1]).norm(dim=1).median())
            if len(beside)
            else 0.0
        )
        fine, locks = strand_detail(self.points[where], middle, texel_mm)
        # As factors on the hair's color, so dark hair stays dark: its strands never go below black.
        fine_tone, lock_tone = (
            (cfg.strand_strength * t / tone.clamp_min(0.03)).clamp(-cfg.strand_limit, cfg.strand_limit)
            for t in (fine_tone, lock_tone)
        )
        even = 0.5 * (fine_tone**2 + lock_tone**2)  # keeps the mean color
        out[where] = torch.exp(fine[:, None] * fine_tone + locks[:, None] * lock_tone - even)
        # The hair's edge is not a line: where hair meets skin, strands reach out and skin shows between.
        edge = 4 * hairy[where] * (1 - hairy[where])
        ragged = hairy.clone()
        ragged[where] = (hairy[where] + cfg.ragged_edge * edge * fine).clamp(0, 1)
        return out, ragged

    def _low(self, values: torch.Tensor, weight: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
        """The weighted Gaussian blur of texel values in the UV map (``sigma`` in texels, the bands' split
        if not given), at a quarter of its size. (T, C)."""
        step = 4 if self.texels.size >= 256 else 1
        num = F.avg_pool2d(self._image(values * weight[:, None])[None], step)
        den = F.avg_pool2d(self._image(weight[:, None])[None], step)
        sigma = (sigma or self.cfg.smooth_texels) / step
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

    def _with_fill(
        self, color: torch.Tensor, seen: torch.Tensor, hair: torch.Tensor, ear: tuple | None = None
    ) -> torch.Tensor:
        """Seen colors where seen, the fill elsewhere, mixed by how well seen. (T, 3).

        The fill has three materials, each with its own color and its own detail: hair on the scalp (if the
        person has hair), beard under the chin and on the jaw (if the person has a beard there), and skin
        everywhere else, the neck included."""
        cfg = self.cfg
        shade = self._on_texels(self._shade())  # (T,) how much a hollow darkens the fill
        well = seen > 0.9
        none = torch.zeros_like(well)
        eyes, zone = self.regions.get("eyes", none), self.regions.get("beard", none)
        shade = torch.where(eyes, shade.clamp_min(0.55), shade)  # the lids' inner rims: not black lines
        shade = shade + self.near_ear * (shade.clamp_min(cfg.ear_shade) - shade)
        labeled = hair > 0.5
        is_hair = (labeled & ~zone).float()  # in the beard zone the segmenter's hair is beard
        energy = self._energy(color, (seen > 0.5) & ~eyes)
        plain = well & ~labeled & ~eyes & ~zone
        level = _median(energy[plain][:, None], fallback=(1.0,))[0]  # the fine detail of plain skin
        # Beard is rough and dark: rougher than plain skin, and than a blurred photo's plain skin, whose
        # level is next to nothing; and darker than the skin, which a lit chin's pores and shine are not.
        lum = color @ torch.tensor(LUMA, device=self.dev)
        rough = energy > max(cfg.beard_energy * float(level), cfg.beard_detail)
        smooth = self._low(lum[:, None], ((seen > 0.5) & ~eyes).float())[:, 0]  # its tone, not its grain
        dark = smooth < _median(lum[plain][:, None], fallback=(1.0,))[0]
        is_beard = (zone & (seen > 0.5) & (labeled | (rough & dark))).float()
        is_skin = (1 - is_hair) * (1 - is_beard)

        skin_ref = _median(color[well & (is_skin > 0) & ~eyes], fallback=(0.75, 0.6, 0.5))
        dark = tuple(0.3 * x for x in skin_ref.tolist())
        hair_ref = _median(color[well & (is_hair > 0)], fallback=dark)
        beard_ref = _median(color[well & (is_beard > 0)], fallback=dark)
        albedo = (color / shade[:, None]).clamp(0, 1.5)  # the seen colors are shaded already: undo it
        # Under the jaw the photos' light, which comes from in front and above, leaves the skin in the
        # chin's shadow: darker and yellower. That is no color to carry on over the underside of the chin,
        # which the app lights itself. The fill there comes from the surfaces that face the light.
        under = self._underside()
        lit = seen * (1 - under)
        skin = self._mesh_fill(albedo, lit * is_skin, skin_ref, cfg.fill_reach_mm)
        hair_fill = self._mesh_fill(albedo, seen * is_hair, hair_ref, cfg.fill_reach_mm)
        beard_fill = self._mesh_fill(albedo, lit * is_beard, beard_ref, cfg.fill_reach_mm)

        # Where the unseen part is hair: the scalp, if the person has hair. An ear is never hair, and its
        # skin says nothing about the scalp next to it.
        not_ear = (~self.regions["ears"]).float() if "ears" in self.regions else torch.ones_like(seen)
        hair_prior = self._prior("scalp", seen, is_hair, cfg.has_hair)
        hairy = self._material(is_hair, seen * not_ear, hair_prior) * not_ear
        if ear is not None and len(ear) > 2:  # but where the photos show hair on the fitted ear, it is hair
            hairy = torch.maximum(hairy, ear[2])
        strands, ragged = self._strands(color, well & (is_hair > 0), hairy, hair_ref)
        if ear is not None and "ears" in self.regions:  # on an ear, plain hair: strands on its folds smeared
            ears = self.regions["ears"].float()[:, None]
            on_ear = self._low(ears, torch.ones_like(seen), cfg.ear_blend_texels)[:, 0]
            strands = strands + on_ear[:, None] * (1 - strands)
            hairy = ragged + on_ear * (hairy - ragged)
        else:
            hairy = ragged
        # Where it is beard: the beard zone, if the person has a beard there. The beard under the chin goes
        # by the jaw's underside where the photos show it well (a photo from below), else by the jaw and the
        # cheeks: the stubble they show goes on under the chin, down to the neck, as dense as theirs. What
        # the front and side photos show of the underside is too flat and too dim to tell stubble from skin.
        from_below = (under * (seen > 0.5) * zone).sum() > 0.02 * zone.sum()
        beard_prior = self._prior("beard", seen * under if from_below else lit, is_beard, cfg.has_beard)
        stubble = not from_below and bool(beard_prior.any())  # the jaw's look, stubble and skin, goes on
        if stubble:
            beard_fill = self._mesh_fill(albedo, lit * zone, beard_ref, cfg.fill_reach_mm)
        material = torch.ones_like(is_beard) if stubble else is_beard
        beardy = self._material(material, seen * zone * (1 - under), beard_prior) * (1 - hairy)

        tone = skin  # the lit skin's smooth color, before its pores
        image = self._image(color)

        def quilt(where: torch.Tensor, seed: int, turn_deg: float | None = None) -> torch.Tensor:
            return self._at_texels(self._detail_quilt(image, self._image(where[:, None]), seed, turn_deg))

        calm = (well & (is_skin > 0) & ~eyes & ~zone & (energy < level)).float()  # pores, not brows
        skin_quilt = cfg.skin_detail * quilt(calm, 1)
        if ear is not None and "ears" in self.regions:  # the ears and the skin right around them
            pores = (color - self._low(color, calm))[calm > 0]
            spread = pores.std() if len(pores) > 100 else torch.tensor(0.02, device=self.dev)
            light = self._lighting(color, well & (is_skin > 0) & ~eyes)
            ear_skin = self._ear_skin(*ear[:2], shade, skin, skin_quilt, spread, light)
            skin = self.near_ear[:, None] * ear_skin + (1 - self.near_ear[:, None]) * (skin + skin_quilt)
        else:
            skin = skin + skin_quilt
        if ear is not None and "ears" in self.regions:
            skin = self._ear_tint(color, seen, skin, shade)
        fill = hairy[:, None] * hair_fill * strands
        # The beard's grain comes from the cheeks below the mouth, which the photos show well, also under
        # the chin, which they hardly show: squares of the cheeks' own texture, kept the way it grows. The
        # FLAME map has about as many texels per mm there as under the chin, and the cheeks' down is the
        # map's down, as is the way from the chin to the throat. Its color stays that of the beard beside it.
        side = ((self.normals[:, 0].abs() - 0.3) / 0.3).clamp(0, 1)  # facing sideways
        grain = quilt(seen * zone * (1 - under) * side, 2, cfg.beard_turn_deg)
        if not grain.any():  # no cheek seen whole: any seen beard
            grain = quilt(seen * is_beard, 2, cfg.beard_turn_deg)
        fill = fill + beardy[:, None] * (beard_fill + grain)
        fill = fill + (1 - hairy - beardy)[:, None] * skin
        if cfg.shadow_lift > 1 and (seen * under).sum() > 100:
            # What the photos do show of the underside they show in the chin's shadow, darker and yellower
            # than the fill beside it. Its skin takes the lit skin's tone, each channel for itself, and
            # keeps its own detail. Beard is left as it is: lifted, its dark hairs turn orange.
            there = seen * under
            lift = self._low(tone * shade[:, None], there) / self._low(color, there).clamp_min(0.02)
            near_beard = self._low(is_beard[:, None], there, 4 * cfg.smooth_texels)[:, 0]  # within 6 mm
            bare = under * (1 - 2 * near_beard).clamp(0, 1) * (1 - beardy)
            color = color * (1 + bare[:, None] * (lift.clamp(1, cfg.shadow_lift) - 1))
        fill = fill * shade[:, None]
        if ear is not None and "ears" in self.regions:
            seen = self._ear_seam(seen)
        # Under the chin the photos stop at once where the chin hides the rest from them: a hard edge, the
        # photo's stubble and shadow on one side, the fill on the other, around a flat patch. There the
        # photo fades into the fill over a few mm.
        edge = self._low(seen[:, None], torch.ones_like(seen), cfg.underside_fade_texels)[:, 0]
        seen = seen + under * (torch.minimum(seen, edge) - seen)
        return seen[:, None] * color + (1 - seen[:, None]) * fill

    def _ear_skin(self, ear_color, ear_known, shade, skin, skin_quilt, spread, light) -> torch.Tensor:
        """(T, 3) the skin of the ears and around them. Each ear's tone is that of the skin the photos show
        where the fitted ear lands (the real ear is close by), lit across the fitted ear's folds by the
        light of the photos (``light``). Its finest texture comes from there too, where seen: the detail
        below 1.5 mm, softly limited to twice the pores' spread, so the real ear's folds, a few mm off,
        never draw lines on the fitted one. On top, the quilted pores of the face at full strength."""
        basis = torch.cat([torch.ones_like(self.normals[:, :1]), self.normals], 1)
        lit = basis @ light  # (T,) brightness the photos' light gives each texel's facing
        limit = 2 * spread.clamp_min(1e-3)
        detail = limit * torch.tanh((ear_color - self._low(ear_color, ear_known)) / limit)
        fine = skin_quilt / self.cfg.skin_detail + ear_known[:, None] * detail  # pores at full strength
        out = skin + fine  # where an ear has too few samples: the filled skin
        albedo = (ear_color / shade[:, None]).clamp(0, 1.5)
        for sign in (1.0, -1.0):
            side = sign * self.points[:, 0] > 0
            sampled = side & self.regions["ears"] & (ear_known > 0.2)
            if sampled.sum() >= 200:
                tone = _median(albedo[sampled], fallback=(0.75, 0.6, 0.5))
                relief = (lit[side] / lit[sampled].median().clamp_min(1e-3)).clamp(*self.cfg.ear_relief)
                out[side] = tone * relief[:, None] + fine[side]
        return out

    def _underside(self) -> torch.Tensor:
        """(T,) 1 where the lower face and the neck face down (the underside of the jaw and the chin), 0
        where they face forward or up, and everywhere from the lower lip up."""
        if "beard" not in self.regions or not self.regions["beard"].any():
            return torch.zeros_like(self.open_texels)
        # The beard zone starts at the mouth: from 10 mm lower, under the lower lip and its fold.
        mouth = self.points[self.regions["beard"], 1].max() - 10.0
        down = ((-self.normals[:, 1] - 0.1) / 0.3).clamp(0, 1)
        return down * (self.points[:, 1] <= mouth)

    def _nose_parts(self, faces: np.ndarray) -> None:
        """Where the nose's underside is (``nose_under``) and where its nostrils open (``nostrils``).

        The nostrils are the ``nostrils`` region (``nose.nostrils``), as soft as given. The underside is
        the nose's mask with the subnasale and the alar base around it, where it faces down, below the
        tip."""
        from noseme_ml.nose.nostrils import neighbors

        nose = self.vertex_regions["nose"] > 0.5
        near_of = neighbors(faces, self.n_vertices)
        near = nose | (near_of @ nose > 0)  # one ring: the subnasale, not the lip
        around = near | (near_of @ near > 0)  # and the cheek and lip skin right at the nose
        self.nose_near = self._on_texels(torch.as_tensor(around, dtype=torch.float32, device=self.dev))
        if "nostrils" in self.vertex_regions:  # soft: 1 inside, 0 outside
            inside = torch.as_tensor(self.vertex_regions["nostrils"], dtype=torch.float32, device=self.dev)
            self.nostrils = self._on_texels(inside)
        tip = float(self.vertices[nose][np.argmax(self.vertices[nose, 2]), 1])
        down = ((-self.normals[:, 1] - 0.25) / 0.35).clamp(0, 1)
        below = ((tip - self.points[:, 1]) / 4.0).clamp(0, 1)
        grown = self._on_texels(torch.as_tensor(near, dtype=torch.float32, device=self.dev))
        self.nose_under = down * below * grown

    def _nostril_match(self, rgb: np.ndarray, u, v, facing, in_sight) -> tuple | None:
        """``(shift (T, 2), held (T,), keep (T,))``: pixels to add to each texel's place in a photo so that
        the photo's nostrils land on the head's, how much each texel is held by that, and a factor on its
        weight; or None. Only a photo that sees the nose's underside squarely (from below) shows its
        nostrils; a photo from below is posed without landmarks, a few mm off on the nose.

        Each nostril of the head (its inside, as the photo's camera sees it) is a patch in the photo. The
        photo's nostril is the dark blob there (``nose.nostrils.photo_nostril``). The patch's middle and
        spread (its covariance) are moved onto the blob's, by a shift and a stretch (``nostril_stretch``).
        The move is full within the nostril and fades out ``nostril_reach_mm`` beyond it on the head, the
        two sides' moves mixed where they meet at the columella. The head's nostril is never quite the
        photo's: skin of the head that still lands on the photo's dark hole takes nothing from it
        (``keep``), and is filled."""
        from noseme_ml.nose.nostrils import photo_nostril

        cfg = self.cfg
        under = self.nose_under > 0.5
        if not bool((self.nostrils > 0.5).any()) or under.sum() < 50:
            return None
        if float((facing[under] > 0.6).float().mean()) < 0.5:
            return None
        grey = rgb.astype(np.float32) @ np.asarray(LUMA, np.float32)
        places = torch.stack([u, v], 1)
        middle_x = float(self.points[self.regions["nose"], 0].median())
        total = torch.zeros_like(places)
        weights = torch.zeros_like(u)
        windows = []  # (x0, y0, darkness) per side: 0 on the sills' skin, 1 in the darkest of the hole
        for sign in (1.0, -1.0):
            hole = (sign * (self.points[:, 0] - middle_x) > 0) & (self.nostrils > 0.5) & in_sight
            if hole.sum() < 30:
                continue
            found = photo_nostril(grey, places[hole].cpu().numpy(), cfg.nostril_contrast)
            if found is None:
                continue
            middle, target, matrix = (
                torch.as_tensor(x, dtype=torch.float32, device=self.dev)
                for x in found.move(cfg.nostril_stretch)
            )
            move = target + (places - middle) @ matrix.T - places
            center = self.points[hole].mean(0)
            reach = float((self.points[hole] - center).norm(dim=1).max())
            fade = (reach + cfg.nostril_reach_mm - (self.points - center).norm(dim=1)) / cfg.nostril_reach_mm
            fade = fade.clamp(0, 1)
            fade = fade * fade * (3 - 2 * fade)
            total += fade[:, None] * move
            weights += fade
            darkness = torch.as_tensor(found.darkness, dtype=torch.float32, device=self.dev)
            windows.append((found.x0, found.y0, darkness))
        if not bool((weights > 0).any()):
            return None
        shift = total / weights.clamp_min(1)[:, None]
        keep = torch.ones_like(u)
        moved = places + shift
        skin_side = 1 - (2 * self.nostrils).clamp(max=1)  # the head's skin, outside its nostrils
        for x0, y0, darkness in windows:
            rows, cols = darkness.shape
            x, y = (moved[:, 0] - x0).round().long(), (moved[:, 1] - y0).round().long()
            inside = (x >= 0) & (x < cols) & (y >= 0) & (y < rows)
            hole = torch.zeros_like(u)
            hole[inside] = ((darkness[y[inside], x[inside]] - 0.35) / 0.3).clamp(0, 1)
            keep = keep * (1 - hole * skin_side)
        return shift, weights.clamp(max=1), keep

    def _nose_facing(self, facing: torch.Tensor) -> torch.Tensor:
        """(T,) a factor on a photo's weights: on the nose's underside a photo that sees it at a slant
        (``nose_facing``) gives nothing. The front photo sees the columella and the sills edge-on, and its
        few pixels there would stretch into streaks; a photo from below sees them squarely."""
        start, end = self.cfg.nose_facing
        square = ((facing - start) / (end - start)).clamp(0, 1)
        return 1 - self.nose_under * (1 - square)

    def _nose_underside(self, out: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """(T, 3) ``out`` with the nose's underside as the app should light it: in the lit skin tone of
        the nose's tip, the photos' light and the shadow under the nose taken off, as under the chin. Its
        fine detail stays (a photo from below gives its own, else the pores of the fill), softly limited,
        and its own hollows darken it a little (``nose_relief``): the alar base's crease is a soft shade,
        not a black wedge. The nostrils are dark inside, with a soft edge (``nostril_dark``)."""
        cfg = self.cfg
        if not bool((self.nose_under > 0).any()):
            return out
        nose = self.regions["nose"]
        tip = self.points[nose][self.points[nose, 2].argmax()]
        lit = nose & (seen > 0.9) & (self.normals[:, 2] > 0.5) & (self.nose_under == 0)
        lit &= (self.points - tip).norm(dim=1) < 20.0
        lum = out @ torch.tensor(LUMA, device=self.dev)
        if lit.sum() > 100:  # the tip's shine is no part of its tone
            lit &= lum <= lum[lit].quantile(0.8)
        fallback = _median(out[nose & (seen > 0.9)], fallback=(0.75, 0.6, 0.5)).tolist()
        tone = _median(out[lit], fallback=tuple(fallback))
        open_ = 1 - self.nostrils  # the nostrils' inside is no part of the skin's smooth color
        low = self._low(out, open_)
        # The wings' rims turn from the side to below within a mm or two: the change is spread over ~3 mm.
        under = self._low((self.nose_under * open_)[:, None], torch.ones_like(seen), 2 * cfg.smooth_texels)
        under = torch.maximum(under, self.nose_under[:, None]) * open_[:, None]
        # Its smooth color: at its edges that of the skin next to it (the cheek, the lip, the wings' sides),
        # so no edge draws a line, and toward its middle the tip's lit tone (``nose_tone_mm``). Its hollows a
        # little darker. Its fine detail is the photos' (or the fill's pores), softly limited: a photo from
        # below sees it squarely and keeps more of it, but its shadows in the creases are the room's light.
        known = seen * (1 - under[:, 0]) * open_
        smooth = self._mesh_fill(low, known, tone.cpu().numpy(), cfg.nose_tone_mm)
        limit = (cfg.nose_detail[0] + (cfg.nose_detail[1] - cfg.nose_detail[0]) * seen)[:, None]
        relief = ((self.open_texels - 0.2) / 0.5).clamp(cfg.nose_relief, 1)
        # Unseen, the crease where the wings and the sills meet the cheek and the lip is shaded as a photo
        # from below shows it: a soft shadow that reaches over the wings' lower edge, so that edge is no
        # light rim. The hollows' shade spread over ~2 mm (``nose_crease``).
        crease = self._low(self.open_texels[:, None], torch.ones_like(seen), 1.4 * cfg.smooth_texels)[:, 0]
        darkest, start, span = cfg.nose_crease
        shaded = ((torch.minimum(crease, self.open_texels) - start) / span).clamp(darkest, 1)
        relief = seen * relief + (1 - seen) * shaded
        skin = smooth * relief[:, None] + limit * torch.tanh((out - low) / limit)
        out = (1 - under) * out + under * skin
        inside = self.nostrils[:, None]
        dark = tone * torch.tensor(cfg.nostril_dark, device=self.dev)
        return (1 - inside) * out + inside * dark

    def _lighting(self, color: torch.Tensor, skin: torch.Tensor) -> torch.Tensor:
        """(4,) the photos' light as brightness = c0 + c . normal (Lambert, first order), fitted on the
        well-seen skin relative to its median. A flat (1, 0, 0, 0) when there is too little skin."""
        flat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        idx = torch.nonzero(skin)[:, 0]
        if len(idx) < 1000:
            return flat
        idx = idx[:: max(1, len(idx) // 200_000)]
        lum = color[idx] @ torch.tensor(LUMA, device=self.dev)
        basis = torch.cat([torch.ones_like(lum[:, None]), self.normals[idx]], 1)
        fit = torch.linalg.lstsq(basis.cpu().double(), (lum / lum.median().clamp_min(1e-3)).cpu().double())
        return fit.solution.float().to(self.dev)

    def _prior(self, region: str, seen: torch.Tensor, material: torch.Tensor, share: float) -> np.ndarray:
        """(V,) the region's vertex mask if the seen part of it is at least ``share`` of the material."""
        if region not in self.regions:
            return np.zeros(self.n_vertices)
        inside = self.regions[region]
        seen_inside = (seen * inside).sum()
        if seen_inside > 0 and (seen * inside * material).sum() / seen_inside > share:
            return self.vertex_regions[region]
        return np.zeros(self.n_vertices)

    def _material(self, material: torch.Tensor, known: torch.Tensor, prior: np.ndarray) -> torch.Tensor:
        """(T,) 0..1 how much of the fill is the material: seen nearby, else the prior, with a soft edge."""
        filled = self._mesh_fill(material[:, None], known, prior[:, None], self.cfg.hair_reach_mm)[:, 0]
        filled = ((filled - 0.3) / 0.4).clamp(0, 1)
        return filled * filled * (3 - 2 * filled)

    def _energy(self, color: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        """(T,) the mean fine detail (luminance off its 1.5 mm blur) within 17 texels, over ``where``."""
        lum = color @ torch.tensor(LUMA, device=self.dev)
        detail = (lum - self._low(lum[:, None], where.float())[:, 0]).abs() * where
        around = lambda x: self._at_texels(F.avg_pool2d(self._image(x[:, None])[None], 17, 1, 8)[0])[:, 0]  # noqa: E731
        return around(detail) / around(where.float()).clamp_min(1e-6)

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

    def _detail_quilt(
        self, color: torch.Tensor, weight: torch.Tensor, seed: int = 0, turn_deg: float | None = None
    ) -> torch.Tensor:
        """Fine detail for a filled part. The map is covered with overlapping squares, each the detail of a
        random well-seen square of ``color`` (``weight`` near 1), blended with a soft window. Each square is
        turned at random, any way, or at most ``turn_deg`` either way if given (stubble keeps the way it
        grows); half are mirrored across their strands. Random sources, turns and soft edges: no pattern
        repeats and no seam shows. Blending flattens the detail, so its contrast is set back to the
        sources'. The colors stay those of the fill."""
        size, dev = color.shape[-1], self.dev
        k = min(self.cfg.swatch_texels, size // 4)
        if k < 16:  # a map too small to hold a square with detail in it
            return torch.zeros_like(color)
        reach = (3 * k + 3) // 4  # a square turned any way stays this close to its center (> k / sqrt 2)
        stride = max(k // 8, 2)
        score = F.avg_pool2d(weight[None], 2 * reach, stride=stride)[0, 0]
        good = torch.nonzero(score > 0.8)  # well-seen circles around candidate source centers
        if len(good) == 0:
            return torch.zeros_like(color)
        smooth = F.interpolate(F.avg_pool2d(color[None], 16), size=(size, size), mode="bilinear")[0]
        detail = color - smooth
        lum = (detail * torch.tensor(LUMA, device=dev)[:, None, None]).sum(0)
        gx = F.pad(lum[:, 2:] - lum[:, :-2], (1, 1))[None, None]
        gy = F.pad(lum[2:] - lum[:-2], (0, 0, 1, 1))[None, None]
        pool = lambda x: F.avg_pool2d(x, 2 * reach, stride=stride)[0, 0][good[:, 0], good[:, 1]]  # noqa: E731
        jxx, jyy, jxy = pool(gx * gx), pool(gy * gy), pool(gx * gy)
        strand = 0.5 * torch.atan2(2 * jxy, jxx - jyy) + torch.pi / 2  # across the strongest change

        hop = k // 2
        n = (size - k) // hop + 2  # squares per side, so they cover the map
        gen = torch.Generator().manual_seed(seed)
        pick = torch.randint(len(good), (n * n,), generator=gen).to(dev)
        source_row = (good[pick, 0] * stride + reach).float()
        source_col = (good[pick, 1] * stride + reach).float()
        middle = (torch.arange(n, device=dev) * hop + k // 2).clamp(max=size - 1)
        target_row, target_col = (x.reshape(-1) for x in torch.meshgrid(middle, middle, indexing="ij"))
        turn = torch.rand(n * n, generator=gen).to(dev) * 2 * torch.pi
        if turn_deg is None:
            turn = turn + torch.pi * torch.randint(2, (n * n,), generator=gen).to(dev)  # strands have no head
        else:  # the source's direction, near enough
            turn = (turn / torch.pi - 1) * turn_deg * torch.pi / 180
        mirror = torch.randint(2, (n * n,), generator=gen).to(dev).bool()[:, None, None]
        o = torch.arange(k, device=dev, dtype=torch.float32) - (k - 1) / 2
        oy, ox = torch.meshgrid(o, o, indexing="ij")
        cos, sin = turn.cos()[:, None, None], turn.sin()[:, None, None]
        dx, dy = cos * ox - sin * oy, sin * ox + cos * oy  # (n*n, k, k) target offset turned into the source
        ux, uy = strand[pick].cos()[:, None, None], strand[pick].sin()[:, None, None]
        along = dx * ux + dy * uy
        dx = torch.where(mirror, 2 * along * ux - dx, dx)  # mirrored across the strands
        dy = torch.where(mirror, 2 * along * uy - dy, dy)
        x, y = source_col[:, None, None] + dx, source_row[:, None, None] + dy
        grid = torch.stack([(x + 0.5) / size * 2 - 1, (y + 0.5) / size * 2 - 1], -1).view(1, -1, k, 2)
        patches = F.grid_sample(detail[None], grid, mode="bilinear", align_corners=False)[0].view(
            3, n * n, k, k
        )

        window = torch.hann_window(k + 2, periodic=False, device=dev)[1:-1]
        window = window[:, None] * window[None, :]
        cover = (n - 1) * hop + k
        flat = (patches * window).permute(0, 2, 3, 1).reshape(1, 3 * k * k, n * n)
        summed = F.fold(flat, (cover, cover), k, stride=hop)[0]
        weights = F.fold(window.reshape(1, k * k, 1).expand(1, k * k, n * n), (cover, cover), k, stride=hop)[
            0
        ]
        out = (summed / weights.clamp_min(1e-6))[:, :size, :size]
        sources = weight[0] > 0.8
        gain = detail[:, sources].std() / out.std().clamp_min(1e-6)
        return out * gain.clamp(1.0, 1.4)


def eye_openings(landmarks_px: np.ndarray, shape: tuple[int, ...], margin_px: int = 3) -> np.ndarray:
    """(H, W) bool: inside the two eye openings of a photo of ``shape``, from its MediaPipe landmarks (x, y
    in pixels), shrunk by ``margin_px`` so the lashes along the lids stay outside (grown, if negative)."""
    import cv2

    mask = np.zeros(shape[:2], np.uint8)
    for contour in EYE_CONTOURS:
        cv2.fillPoly(mask, [np.round(np.asarray(landmarks_px)[list(contour), :2]).astype(np.int32)], 1)
    size = 2 * abs(margin_px) + 1
    change = cv2.erode if margin_px >= 0 else cv2.dilate
    return change(mask, np.ones((size, size), np.uint8)).astype(bool)


def warm_up(
    texels: TexelMap, mesh: UVMesh, vertices_mm: np.ndarray, masks: dict[str, np.ndarray] | None = None
) -> None:
    """Bake ``vertices_mm`` (FLAME, head frame) once from a small grey photo with made-up landmarks: the
    first real head then finds the texel map on the GPU and every kernel loaded. ``masks`` are FLAME's
    vertex masks; with them the ears' and eyes' code runs too."""
    from noseme_ml.export.mesh import vertex_normals

    device = "cuda" if torch.cuda.is_available() else "cpu"
    regions = {}
    if masks:
        eyeballs, ears = (
            masks["left_eyeball"] | masks["right_eyeball"],
            masks["left_ear"] | masks["right_ear"],
        )
        named = {
            "scalp": masks["scalp"],
            "eyes": masks["eye_region"] | eyeballs,
            "eyeballs": eyeballs,
            "ears": ears,
        }
        regions = {name: mesh.split(mask.astype(float)) for name, mask in named.items()}
    points, normals = mesh.split(vertices_mm), vertex_normals(vertices_mm, mesh)
    baker = TextureBaker(texels, mesh, points, normals, device, regions=regions)
    flip = np.diag([1.0, -1.0, -1.0])  # a camera on +Z looking back at the face (OpenCV axes)
    photo = np.full((256, 192, 3), 128, np.uint8)
    landmarks = np.random.default_rng(0).normal((96.0, 128.0), 20.0, (478, 2))  # runs the eyes' code too
    baker.add(
        photo,
        flip,
        np.array([0.0, 0.0, 600.0]),
        400.0,
        (96.0, 128.0),
        np.full((256, 192), FACE_SKIN, np.uint8),
        landmarks,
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
    """Fill where ``alpha`` (1, H, W) is below 1 from coarser averages of the known part. H, W: powers of 2.

    Down: halve the premultiplied color and the coverage until one pixel is left. Up: each level keeps what it
    knows and takes the rest from the level above, so a hole gets the smooth color of its surroundings.
    """
    levels = [(rgb * alpha, alpha)]
    while min(levels[-1][1].shape[-2:]) > 1:
        color, cover = levels[-1]
        color_sum, cover_sum = F.avg_pool2d(color[None], 2)[0] * 4, F.avg_pool2d(cover[None], 2)[0] * 4
        cover_new = cover_sum.clamp(max=1)
        levels.append((color_sum / cover_sum.clamp_min(1e-8) * cover_new, cover_new))
    out = levels[-1][0] / levels[-1][1].clamp_min(1e-8)
    for color, cover in reversed(levels[:-1]):
        up = F.interpolate(out[None], size=color.shape[-2:], mode="bilinear", align_corners=False)[0]
        out = color + (1 - cover) * up
    return out


def _ring_fill(color: torch.Tensor, known: torch.Tensor, fallback: tuple[float, ...]) -> torch.Tensor:
    """(3, R, T) polar colors, R and T powers of 2, filled where ``known`` (R, T) is False from the known
    cells and smoothed, the turns (last axis) wrapping around. ``fallback`` if almost nothing is known."""
    t = color.shape[2]
    if known.sum() < 20:
        return torch.tensor(fallback, device=color.device)[:, None, None].expand_as(color)
    wide = torch.cat([color, known.float()[None]])
    wide = torch.cat([wide[:, :, t // 2 :], wide, wide[:, :, : t // 2]], 2)
    spread = _gauss(torch.ones_like(wide[None, :1]), EYE_BLUR)[0]
    wide = _gauss(push_pull(wide[:3], wide[3:])[None], EYE_BLUR)[0] / spread
    return wide[:, :, t // 2 : t // 2 + t]


def _ring_profile(color: torch.Tensor, known: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """(3, R, T) polar colors -> the same color all around each ring: the median of its ``known`` cells,
    smoothed over the rings. A ring without known cells takes ``fallback``'s mean there."""
    middle = torch.where(known[None], color, torch.nan).nanmedian(dim=2).values  # (3, R)
    middle = torch.where(torch.isnan(middle), fallback.mean(2), middle)
    return (
        _gauss(middle[None, :, :, None], 3.0)[0].expand_as(color)
        / _gauss(torch.ones_like(middle[None, :1, :, None]), 3.0)[0]
    )


def _white(color: torch.Tensor, known: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """(3, R, T) the white of the eye as one color: the mean of the brightest 15 % of the ``known`` cells
    (the rest is lashes, shade and the pink corners). ``fallback`` when too few are known."""
    cells = color[:, known]  # (3, N)
    if cells.shape[1] < 50:
        return fallback
    grey = cells.mean(0)
    return cells[:, grey >= grey.quantile(0.85)].mean(1)[:, None, None].expand_as(color)


def _min_pool(x: torch.Tensor) -> torch.Tensor:
    """The minimum over the 3 x 3 cells around, for (N, C, H, W)."""
    return -F.max_pool2d(-x, 3, stride=1, padding=1)


def _at_cells(cells: torch.Tensor, u: torch.Tensor, v: torch.Tensor, cell_px: int) -> torch.Tensor:
    """(N,) a (1, 1, rows, cols) map of photo cells read at pixels (u, v), between the cells' centers: a
    ramp over cells then shows no steps on the texels."""
    rows, cols = cells.shape[-2:]
    grid = torch.stack([u / (cols * cell_px) * 2 - 1, v / (rows * cell_px) * 2 - 1], 1)[None, :, None]
    return F.grid_sample(cells, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0, :, 0]


def _soft_mask(
    mask: torch.Tensor, u: torch.Tensor, v: torch.Tensor, sigma_px: float, ramp: tuple[float, float]
) -> torch.Tensor:
    """(N,) how surely a photo's 0 / 1 ``mask`` (H, W) is 1 at pixels (u, v): the mask blurred by
    ``sigma_px`` (at least 0.7 px) and read between the pixels' centers, 0 up to ``ramp[0]`` and 1 from
    ``ramp[1]``. Read pixel by pixel, a small photo's mask edge was a staircase of its pixels on the texture,
    several texels each. Only the part of the photo around the points is blurred."""
    h, w = mask.shape
    if len(u) == 0:
        return torch.zeros_like(u)
    sigma = max(0.7, sigma_px)
    pad = int(3 * sigma) + 2
    x0, x1 = max(int(u.min()) - pad, 0), min(int(u.max()) + pad + 1, w)
    y0, y1 = max(int(v.min()) - pad, 0), min(int(v.max()) + pad + 1, h)
    if x1 <= x0 or y1 <= y0:
        return torch.zeros_like(u)
    soft = _gauss(mask[y0:y1, x0:x1].float()[None, None], sigma)
    grid = torch.stack([(u - x0) / (x1 - x0) * 2 - 1, (v - y0) / (y1 - y0) * 2 - 1], 1)[None, :, None]
    share = F.grid_sample(soft, grid, mode="bilinear", align_corners=False)[0, 0, :, 0]
    return ((share - ramp[0]) / (ramp[1] - ramp[0])).clamp(0, 1)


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
