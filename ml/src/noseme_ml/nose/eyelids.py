"""The eye opening of the front photo: the lid margins moved onto MediaPipe's lid lines and the eyeballs.

FLAME 2023 Open has no eyelid shapes, and the fit's expression prior pulls the lids to neutral, so the
fitted eye is often wider open than the person's and stares. The same offsets as the nose's do the rest:
the 16 lid points of each eye go to their pixels in the front photo (the oblique photos were taken at other
moments, with other lids), and the lid margin is held on the eyeball so that no gap shows from the side.
An eye that is closed in the photo (a blink) is left as the fit made it.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.nose.refine import OffsetConfig, region_of, region_offsets

# MediaPipe's lid ring of each eye, as in texture.bake.EYE_CONTOURS: corner, upper lid, corner, lower lid.
LID_RINGS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
)
# Every lid point counts, also where the lid margin's own surface turns away from the camera.
EYELIDS = OffsetConfig(grow_rings=2, fade_rings=2, landmark_sigma_mm=0.4, lateral_mm=None, facing=-1.0)
MIN_OPEN = 0.18  # lid opening over eye width in the photo; below it the eye is closed or squinting
BALL_GAP_MM = 0.2  # the lid margin rests this far above the eyeball
FAR_MM = 2.5  # a lid point farther than this from the eyeball is not held on it
FRONT = 0.75  # nor one whose direction from the ball's center has a smaller forward (+Z) part than this


def eyelid_offsets(
    vertices: np.ndarray,
    faces: np.ndarray,
    eye_region: np.ndarray,
    balls: list[np.ndarray],
    embedding: tuple[np.ndarray, np.ndarray, np.ndarray],
    camera,
    landmarks_px: np.ndarray,
    config: OffsetConfig = EYELIDS,
) -> np.ndarray:
    """Offsets ``(V, 3)`` mm for the lids. ``balls`` are the two eyeballs' vertex numbers, ``embedding``
    the landmarks' corners ``(N, 3)``, weights ``(N, 3)`` and MediaPipe numbers ``(N,)``, ``camera`` and
    ``landmarks_px`` (MediaPipe's own numbering) the front photo's."""
    corners, weights, numbers = embedding
    row = {int(number): i for i, number in enumerate(numbers)}
    rows = []
    for ring in LID_RINGS:
        px = landmarks_px[list(ring), :2]
        if np.linalg.norm(px[4] - px[12]) > MIN_OPEN * np.linalg.norm(px[0] - px[8]):  # open in the photo
            rows += [row[number] for number in ring if number in row]
    # Only the points that move with the region, as region_offsets keeps them: ``held`` below is per row.
    inside = np.zeros(len(vertices), bool)
    inside[region_of(eye_region, faces, config)[0]] = True
    rows = [r for r in rows if inside[corners[r]].all()]
    if not rows:
        return np.zeros_like(vertices)
    centers = np.stack([vertices[ball].mean(0) for ball in balls])
    radii = np.array(
        [np.linalg.norm(vertices[b] - c, axis=1).mean() for b, c in zip(balls, centers, strict=True)]
    )

    def gaps(points: np.ndarray):  # each point's direction away from its eyeball, and its height above it
        away = points[:, None] - centers  # (N, 2, 3)
        distance = np.linalg.norm(away, axis=2)
        ball, pick = distance.argmin(1), np.arange(len(points))
        return away[pick, ball] / distance[pick, ball, None], distance[pick, ball] - radii[ball] - BALL_GAP_MM

    point = (vertices[corners[rows]] * weights[rows][:, :, None]).sum(1)
    direction, gap = gaps(point)
    # Decided once, on the fitted head: a point near the ball and over its front. At the eye's corners the
    # lid leaves the ball, and only a deep pit could bring it back onto it.
    held = (gap < FAR_MM) & (direction[:, 2] > FRONT)
    pixels = landmarks_px[numbers[rows], :2].astype(np.float64)
    data = (corners[rows], weights[rows], [(camera, pixels)])
    offsets = region_offsets(
        vertices, faces, eye_region, np.zeros(0, int), [], data, config, lambda points: (*gaps(points), held)
    )
    # The lid skin between the points must not sink into the eyeball either. What was inside the ball
    # before (the socket's lining behind the lids) stays where it is.
    moved = np.flatnonzero((np.abs(offsets).sum(1) > 0) & (gaps(vertices)[1] > -BALL_GAP_MM))
    direction, gap = gaps((vertices + offsets)[moved])
    offsets[moved] -= direction * gap.clip(max=0)[:, None]
    return offsets
