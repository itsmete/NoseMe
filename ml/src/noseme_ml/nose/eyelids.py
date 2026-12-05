"""The eye opening of the front photo: the lid margins moved onto MediaPipe's lid lines and the eyeballs.

FLAME 2023 Open has no eyelid shapes, and the fit's expression prior pulls the lids to neutral, so the
fitted eye is often wider open than the person's and stares. The same offsets as the nose's do the rest:
the 16 lid points of each eye go to their pixels in the front photo (the oblique photos were taken at other
moments, with other lids), and the lid margin is held on the eyeball so that no gap shows from the side.
An eye that is closed in the photo (a blink) is left as the fit made it.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from noseme_ml.nose.refine import OffsetConfig, _neighbors, region_of, region_offsets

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
# MediaPipe's lower lid line is the lid's inner rim, where the eyeball ends (within 0.7 mm on five heads).
# The mesh carries those points on the lid's front, 1 mm under its edge, so the fitted edge stood above the
# inner rim and over the iris, and the lashes were painted 3 mm under it. The lower lid slides this far
# down around the eyeball: its edge comes to the inner rim, the lashes 1 to 1.5 mm under it, as on a lid.
LOWER_RIM_MM = 1.5
LOWER_FADE_MM = 9.0  # the slide fades out over this distance below the lid line
SKIN_FACING = 0.3  # lid skin: its normal has at least this much of the direction away from the eyeball
UNFOLD_ROUNDS = 120
UNFOLD_COS = 0.5  # a face turned more than 60 degrees against the template's is folded: it is relaxed
NEAR_MM = 32.0  # and it reaches no point farther than this from the eyeball's center


def eyelid_offsets(
    vertices: np.ndarray,
    faces: np.ndarray,
    eye_region: np.ndarray,
    balls: list[np.ndarray],
    embedding: tuple[np.ndarray, np.ndarray, np.ndarray],
    camera,
    landmarks_px: np.ndarray,
    config: OffsetConfig = EYELIDS,
    template: np.ndarray | None = None,
) -> np.ndarray:
    """Offsets ``(V, 3)`` mm for the lids. ``balls`` are the two eyeballs' vertex numbers, ``embedding``
    the landmarks' corners ``(N, 3)``, weights ``(N, 3)`` and MediaPipe numbers ``(N,)``, ``camera`` and
    ``landmarks_px`` (MediaPipe's own numbering) the front photo's. With FLAME's ``template`` ``(V, 3)``
    no face of the region is left folded over, also none that the fit folded."""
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
    inside[np.concatenate(balls)] = False
    if not rows:
        return (
            np.zeros_like(vertices)
            if template is None
            else _unfold(vertices, vertices, faces, template, inside)
        )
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
    # Nor is the lid's own edge and lining pushed out: it faces along the ball or into it, and pushed onto
    # the ball it folds over the skin (a face that shows its back is see-through in a viewer).
    outward, gap = gaps(vertices)
    skin = (_vertex_normals(vertices, faces) * outward).sum(1) > SKIN_FACING
    moved = np.flatnonzero((np.abs(offsets).sum(1) > 0) & (gap > -BALL_GAP_MM) & skin)
    direction, gap = gaps((vertices + offsets)[moved])
    offsets[moved] -= direction * gap.clip(max=0)[:, None]
    skin = np.ones(len(vertices), bool)  # everything but the eyeballs
    skin[np.concatenate(balls)] = False
    for ring in LID_RINGS:
        ring_rows = [row.get(number) for number in ring]
        if all(r in rows for r in ring_rows):  # an open eye with its whole lid line
            line = ((vertices + offsets)[corners[ring_rows]] * weights[ring_rows][:, :, None]).sum(1)
            center = centers[np.linalg.norm(centers - line.mean(0), axis=1).argmin()]
            offsets[skin] += _slide_down((vertices + offsets)[skin], line, center)
    if template is not None:
        offsets += _unfold(vertices + offsets, vertices, faces, template, inside)
    return offsets


def _unfold(
    points: np.ndarray, fit: np.ndarray, faces: np.ndarray, template: np.ndarray, free: np.ndarray
) -> np.ndarray:
    """Offsets that open every folded face among the ``free`` vertices: one turned more than 60 degrees
    against the same face of the template. A face that shows its back is see-through in a viewer.

    The corners of a folded face go, step by step, to where the fitted head ``fit`` has them among their
    neighbours, which evens out what the lid step did to them. Where the fit itself is folded, the
    template's own shape stands in.
    """
    near = _neighbors(faces, len(points))
    near = sparse.diags(1 / np.asarray(near.sum(1)).ravel().clip(1)) @ near
    mine = faces[free[faces].all(1)]

    def normals(v):
        n = np.cross(v[mine[:, 1]] - v[mine[:, 0]], v[mine[:, 2]] - v[mine[:, 0]])
        return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)

    reference, moved = normals(template), points.copy()
    shape = fit - near @ fit  # each vertex against the middle of its neighbours
    bent = np.unique(mine[(normals(fit) * reference).sum(1) < UNFOLD_COS])
    shape[bent] = (template - near @ template)[bent]
    loose = np.zeros(len(points), bool)
    for turn in range(UNFOLD_ROUNDS):
        folded = mine[(normals(moved) * reference).sum(1) < UNFOLD_COS]
        if not len(folded):
            break
        loose[folded] = True  # a corner stays loose, and a fold that holds loosens its neighbours, once
        if turn == 10:
            loose |= free & (near @ loose > 0)
        moved[loose] += 0.5 * ((near @ moved)[loose] + shape[loose] - moved[loose])
        # A fold that the neighbours hold: its face takes the template's own triangle, around its middle.
        still = mine[(normals(moved) * reference).sum(1) < 0]
        want = moved[still].mean(1, keepdims=True) + template[still] - template[still].mean(1, keepdims=True)
        step, count = np.zeros_like(moved), np.zeros(len(moved))
        np.add.at(step, still, want - moved[still])
        np.add.at(count, still, 1)
        moved += 0.5 * step / count.clip(1)[:, None]
    return moved - points


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normal = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
    )
    total = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(total, faces[:, corner], normal)
    return total / np.linalg.norm(total, axis=1, keepdims=True).clip(1e-12)


def _step(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _slide_down(points: np.ndarray, line: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Offsets that turn the lower lid ``LOWER_RIM_MM`` down around the eyeball's left-right axis.

    ``line`` is the lid ring ``(16, 3)`` as in ``LID_RINGS``. A turn about the ball's center keeps every
    point's distance to the ball, so the lid cannot cut into it. The turn is whole from the lid's edge down,
    and fades toward the upper lid, toward the eye's corners and down the cheek.
    """
    upper, lower = line[:9], line[np.r_[8:16, 0]]
    upper, lower = upper[upper[:, 0].argsort()], lower[lower[:, 0].argsort()]
    x, y = points[:, 0], points[:, 1]
    floor, roof = np.interp(x, lower[:, 0], lower[:, 1]), np.interp(x, upper[:, 0], upper[:, 1])
    left, right = lower[0, 0], lower[-1, 0]
    opening = (roof - floor).clip(1e-6)
    weight = _step(2 - (y - floor) / (0.3 * opening))  # 1 up to 0.3 of the opening, 0 from 0.6
    weight *= _step(1 - (floor - y) / LOWER_FADE_MM)
    weight *= _step(np.minimum(x - left, right - x) / (0.35 * (right - left)))
    weight *= _step(
        (NEAR_MM - np.linalg.norm(points - center, axis=1)) / 4
    )  # the lid, not the back of the head
    away = points[:, 1:] - center[1:]
    angle = LOWER_RIM_MM * weight / np.linalg.norm(away, axis=1).clip(6.0)
    turned = np.stack([away[:, 0] * np.cos(angle) - away[:, 1] * np.sin(angle),
                       away[:, 1] * np.cos(angle) + away[:, 0] * np.sin(angle)], 1)  # fmt: skip
    return np.concatenate([np.zeros((len(points), 1)), turned - away], 1)
