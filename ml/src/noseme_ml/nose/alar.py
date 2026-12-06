"""The alar base: the crease under the wing of the nose, where it meets the cheek and the upper lip.

The fit puts that crease where FLAME's shape space and MediaPipe's points leave it: on five heads 0.4 to
2.8 mm above the photo's crease, a different amount on each. (MediaPipe's points 98 and 327 are no guide:
they lie on the crease on one head and 3 mm under it on the next.) Seen from below, the photo's crease was
then painted on the lip under the mesh's wing.

The photo shows the crease itself, as a dark line. Here the mesh's crease is projected into the front photo
and into every photo that shows its side of the nose, the dark line is searched across it, and the crease
vertices go to it. Two photos fix them in all three directions. The wing's lower edge and the nostril sill
follow smoothly; a photo without a clear line (a beard, a flat light) is left out.
"""

from __future__ import annotations

import cv2
import numpy as np

from noseme_ml.nose.profile import project
from noseme_ml.nose.refine import OffsetConfig, region_offsets

# FLAME vertices: the crease from the wing's side to the nostril sill, and the wing's outermost point.
SIDES = (((1604, 1623, 1624), 1607), ((2740, 2751, 2752), 2743))  # the person's left, right
# Around the crease only: the rest of the nose stays as the steps before left it.
ALAR = OffsetConfig(
    grow_rings=3, fade_rings=3, lateral_mm=None, facing=-1.0, iterations=2, landmark_sigma_mm=0.2
)
FAR_SIDE_DEG = 15.0  # a photo turned farther than this to the other side does not show the crease
REACH_MM = (-2.0, 5.0)  # the line is searched from this far inside the mesh's crease to this far outside
STEP_MM = 0.1
BLUR_MM, HALF_MM = 0.3, 0.8  # the photo is smoothed by this much; a line is darker than the skin this far off
MIN_DEPTH = 4.5  # grey levels (of 255) the line is darker than the skin on both sides, along the crease
MAX_SPREAD_MM = 1.0  # the places along the crease agree on the line this well (interquartile range)
SAMPLES = 13  # per stretch of the crease


def crease_shift(photo: np.ndarray, camera, vertices: np.ndarray, side: int) -> tuple[np.ndarray, bool]:
    """Pixels ``(3, 2)`` of the photo's crease for the three crease vertices of ``side`` (0 the person's
    left, 1 right), and whether the photo ``(H, W, 3)`` uint8 RGB shows a clear line there."""
    crease, wing = SIDES[side]
    pixels, cam = project(camera, vertices[[*crease, wing]])
    mm = float(cam[1, 2] / camera.focal_px)  # of one pixel
    corner = pixels[1]
    half = int((REACH_MM[1] + 8.0) / mm)
    x0, y0 = max(int(corner[0]) - half, 0), max(int(corner[1]) - half, 0)
    patch = photo[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    if min(patch.shape[:2]) < 8:
        return pixels[:3], False
    patch = cv2.GaussianBlur(np.float32(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)), (0, 0), BLUR_MM / mm)
    along = np.linspace(0.2, 0.8, SAMPLES)[:, None]  # the middle of the crease, on both sides of its corner
    legs = (pixels[1] - pixels[0], pixels[2] - pixels[1])
    points = np.concatenate([pixels[0] + legs[0] * (0.4 + 0.6 * along), pixels[1] + legs[1] * 0.6 * along])
    normal = np.repeat([[-leg[1], leg[0]] / np.linalg.norm(leg) for leg in legs], SAMPLES, 0)
    normal *= np.sign(((points - pixels[3]) * normal).sum(1))[:, None]  # away from the wing

    def read(reach):  # (samples, steps) grey values ``reach`` mm along the normal
        at = points[:, None] + (reach / mm)[None, :, None] * normal[:, None] - (x0, y0)
        return cv2.remap(patch, np.float32(at[..., 0]), np.float32(at[..., 1]), cv2.INTER_LINEAR)

    reach = np.arange(REACH_MM[0], REACH_MM[1] + 1e-6, STEP_MM)
    valley = (read(reach - HALF_MM) + read(reach + HALF_MM)) / 2 - read(reach)
    best = int(valley.mean(0).argmax())
    spread = np.subtract(*np.percentile(reach[valley.argmax(1)], [75, 25]))
    clear = valley.mean(0)[best] >= MIN_DEPTH and spread <= MAX_SPREAD_MM
    out = (normal[SAMPLES - 1] + normal[SAMPLES]) / 2  # at the corner: between the two stretches
    step = reach[best] / mm * np.stack([normal[0], out / np.linalg.norm(out), normal[-1]])
    return pixels[:3] + step, bool(clear)


def alar_base_offsets(
    vertices: np.ndarray, faces: np.ndarray, views: list, config: OffsetConfig = ALAR
) -> np.ndarray:
    """Offsets ``(V, 3)`` mm that put the crease under each wing on the dark line the photos show there.

    ``views`` pairs each fitted camera with its photo ``(H, W, 3)`` uint8 RGB.
    """
    if not views:
        return np.zeros_like(vertices)
    ids = np.array([v for crease, _ in SIDES for v in crease])
    mask = np.zeros(len(vertices), bool)
    mask[ids] = True
    # A landmark is a mix of a face's corners: here the first corner of a face at the vertex, alone.
    first = [faces[(faces == v).any(1)][0] for v in ids]
    corners = np.stack(
        [np.roll(face, -int(np.argmax(face == v))) for face, v in zip(first, ids, strict=True)]
    )
    weights = np.tile([1.0, 0.0, 0.0], (len(ids), 1))
    data = []
    for camera, photo in views:
        pixels, use = np.zeros((len(ids), 2)), np.zeros((len(ids), 2))
        for side, turn in ((0, camera.azimuth_deg), (1, -camera.azimuth_deg)):  # +X is the person's left
            if turn > -FAR_SIDE_DEG:
                rows = slice(3 * side, 3 * side + 3)
                pixels[rows], use[rows] = crease_shift(photo, camera, vertices, side)
        if use.any():
            data.append((camera, pixels, use))
    if not data:
        return np.zeros_like(vertices)
    return region_offsets(vertices, faces, mask, np.zeros(0, int), [], (corners, weights, data), config)
