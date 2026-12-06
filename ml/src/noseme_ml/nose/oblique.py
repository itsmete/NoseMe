"""The dorsum from the turned slot photos: the nose's outline against the background.

The profile steps (``nose.profile``) take the dorsum from a 90 degree photo, whose outline is the face's
midline. Without one the dorsum stays what the shape model gives, and FLAME, SMIRK and VGGT are all smooth
there: a hump the photos show is lost. A 45 degree slot photo is often turned further, and the nose then
stands out against the background from the nasion to the tip, hump and all, and on around the tip's lobule
to the columella. Where the tip sits (how far out, how low) is much of what makes a nose look straight or
hooked, so the outline runs on to the subnasale; hair over the radix is cut off it.

At such an angle the outline is not the midline. So the head's own outline in that camera is matched: the
nose vertices that lie on the projected head's outline (``profile.on_outline``) should lie on the photo's
outline, each along the outline's normal (``refine.region_offsets``). Which vertices those are is found again
in every round, as the nose moves. The offsets are smooth over the nose and fade out at its border. They are
much smoother across the nose than along it: the ridge moves as one piece, its profile can still bend.

An outline can be wrong (hair, a collar, a badly fitted camera). So an offset over ``CAP_MM`` is kept only
where both turned photos ask for it: each photo's offsets are also solved on their own, and each must carry
enough of the joint offset (``AGREE_SHARE``). Elsewhere, and with only one turned photo, it is capped.
"""

from __future__ import annotations

import cv2
import numpy as np

from noseme_ml.nose.contour import _longest_run, _snap
from noseme_ml.nose.profile import project
from noseme_ml.nose.refine import OffsetConfig, region_offsets
from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN, HAIR

NASION, TIP = 3542, 3526  # FLAME vertices (export.vertices.LANDMARKS)
SLOTS = ("left45", "right45")
TURNED_DEG = (30.0, 75.0)  # a fitted camera turned this far shows the nose against the background
# The outline is taken from this far above the nasion to this far below the tip, and cut where it turns from
# the columella to the lip: the photo's tip may sit lower than the fitted one, and its lobule is shape too.
ABOVE_MM, BELOW_MM = 6.0, 14.0
NOSE_FROM_MM = 10.0  # the photo's tip is the most outward outline point at least this far under the nasion
ROWS_BELOW_MM = 15.0  # nose vertices this far under the tip may lie on the outline (lobule, columella)
HAIR_POINTS = 3  # an outline point is on hair when most points this close (each way) have hair inside
CROP_MARGIN = 0.25  # of the projected head's size, around it: the segmenter runs on that crop
OBLIQUE = OffsetConfig(smooth=30.0, outlier_mm=4.0, along=0.1)  # the profile may bend, the ridge stays whole
MIN_POINTS = 20
CAP_MM = 2.0  # an offset only one turned photo asks for, or one the photos disagree on, is held to this
# A turned photo supports an offset by the share of it that the photo alone asks for. Under the first share
# the offset is capped, over the second it is kept whole. A forward move seen from 30 degrees has a share of
# sin^2(30) = 0.25, from 45 degrees 0.5; a move the photos only reach together (they pull apart) has less.
AGREE_SHARE = (0.2, 0.3)


def pointing(camera, vertices: np.ndarray) -> float:
    """1 if the nose points to the photo's right (+x) in this camera, -1 if to its left."""
    tip, middle = project(camera, np.stack([vertices[TIP], vertices.mean(0)]))[0]
    return float(np.sign(tip[0] - middle[0]) or 1.0)


def nose_side(person: np.ndarray, camera, vertices: np.ndarray, corner=(0, 0)) -> np.ndarray | None:
    """``(N, 2)`` pixels (x, y), top to bottom, of the outline of the mask ``person`` (a crop at ``corner``
    of the photo) beside the nose: on the side the nose points to, from ``ABOVE_MM`` over the nasion through
    the outline's own tip to the subnasale (at most ``BELOW_MM`` under the fitted tip). None if the outline
    does not run there."""
    loops, _ = cv2.findContours(person.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not loops:
        return None
    loop = max(loops, key=len)[:, 0].astype(np.float64) + corner
    (nasion, tip), cam = project(camera, vertices[[NASION, TIP]])
    middle = project(camera, vertices.mean(0, keepdims=True))[0][0]
    px = camera.focal_px / cam[1, 2]  # pixels per mm at the tip
    band = (loop[:, 1] > nasion[1] - ABOVE_MM * px) & (loop[:, 1] < tip[1] + BELOW_MM * px)
    band &= (loop[:, 0] - middle[0]) * pointing(camera, vertices) > 0
    run = _longest_run(band)
    if len(run) < MIN_POINTS:
        return None
    line = loop[run] if loop[run[0], 1] < loop[run[-1], 1] else loop[run[::-1]]
    out = (line[:, 0] - middle[0]) * pointing(camera, vertices)
    nose = np.flatnonzero(line[:, 1] > nasion[1] + NOSE_FROM_MM * px)
    if len(nose) == 0:
        return None
    tip = int(nose[np.argmax(out[nose])])
    end = tip + int(np.argmin(out[tip:]))  # the subnasale: the deepest point under the tip, before the lip
    return line[: end + 1] if end + 1 >= MIN_POINTS else None


def _longest_open_run(keep: np.ndarray) -> np.ndarray:
    """Indices of the longest run of True in a line (not a loop)."""
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
    if len(edges) == 0:
        return np.zeros(0, int)
    begin, end = edges[::2], edges[1::2]
    best = int(np.argmax(end - begin))
    return np.arange(begin[best], end[best])


def off_hair(line: np.ndarray, classes: np.ndarray, corner=(0, 0)) -> np.ndarray | None:
    """The longest part of an outline of the person (pixels of the photo; ``classes`` of a crop at
    ``corner``) that does not run along hair: hair over the brow or the radix is not the face's outline."""
    at = np.round(line - corner).astype(int)
    height, width = classes.shape
    hair = classes[at[:, 1].clip(0, height - 1), at[:, 0].clip(0, width - 1)] == HAIR
    size = 2 * HAIR_POINTS + 1
    hair = np.convolve(hair.astype(float), np.ones(size) / size, "same") > 0.5
    run = _longest_open_run(~hair)
    return line[run] if len(run) >= MIN_POINTS else None


def nose_outline(rgb: np.ndarray, segmenter, camera, vertices: np.ndarray) -> np.ndarray | None:
    """The person's outline beside the nose in a turned photo (``nose_side``), from the segmenter run on a
    crop around the head, without the part along hair (``off_hair``), and moved to the strongest image edge
    next to it (``contour._snap``)."""
    height, width = rgb.shape[:2]
    pixels, _ = project(camera, vertices)
    low, high = pixels.min(0), pixels.max(0)
    pad = CROP_MARGIN * float(max(high - low))
    x0, y0 = int(max(0, low[0] - pad)), int(max(0, low[1] - pad))
    x1, y1 = int(min(width, high[0] + pad)), int(min(height, high[1] + pad))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    crop = rgb[y0:y1, x0:x1]
    classes = segmenter.classes(crop)
    if not (classes == FACE_SKIN).any():
        return None
    line = nose_side(classes != BACKGROUND, camera, vertices, (x0, y0))
    if line is not None:
        line = off_hair(line, classes, (x0, y0))
    if line is None:
        return None
    snapped = _snap(line - (x0, y0), cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)) + (x0, y0)
    return snapped[::2]


def oblique_lines(vertices: np.ndarray, cameras: list, views: list, images: dict, segmenter) -> list:
    """(camera, outline, its outward side) of each turned slot photo that shows the nose against the
    background."""
    if segmenter is None:
        return []
    found = []
    for view, camera in zip(views, cameras, strict=True):
        if view not in SLOTS or view not in images:
            continue
        if not TURNED_DEG[0] <= abs(camera.azimuth_deg) < TURNED_DEG[1]:
            continue
        line = nose_outline(images[view], segmenter, camera, vertices)
        if line is not None:
            found.append((camera, line, np.array([pointing(camera, vertices), 0.0])))
    return found


def dorsum_rows(vertices: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """The nose vertices that may be on its outline in a turned photo: from the nasion down through the tip's
    lobule to the columella."""
    top, bottom = vertices[NASION, 1] + 2.0, vertices[TIP, 1] - ROWS_BELOW_MM
    height = vertices[:, 1]
    return np.flatnonzero(nose.astype(bool) & (height < top) & (height > bottom))


def agreement(joint: np.ndarray, alone: np.ndarray) -> np.ndarray:
    """``(V,)`` from 0 to 1: how far every turned photo supports the ``joint`` offsets ``(V, 3)``. A photo's
    support is the part of the joint offset its own offsets ``alone[i]`` ask for, as a share of it; the least
    supporting photo's share is ramped over ``AGREE_SHARE``."""
    size2 = np.maximum((joint * joint).sum(1), 1e-12)
    share = ((alone * joint).sum(2) / size2).min(0)
    t = np.clip((share - AGREE_SHARE[0]) / (AGREE_SHARE[1] - AGREE_SHARE[0]), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def oblique_offsets(
    vertices: np.ndarray, faces: np.ndarray, nose: np.ndarray, lines: list, config: OffsetConfig = OBLIQUE
) -> np.ndarray:
    """(V, 3) mm that put the nose's outline in each turned photo on the photo's (``oblique_lines``). Where
    the photos do not all support an offset (``agreement``; with one photo, nowhere) it is held to
    ``CAP_MM``."""
    if not lines:
        return np.zeros_like(vertices)
    rows = dorsum_rows(vertices, nose)
    joint = region_offsets(vertices, faces, nose, rows, lines, config=config)
    agree = np.zeros(len(vertices))
    if len(lines) > 1:
        alone = np.stack([region_offsets(vertices, faces, nose, rows, [one], config=config) for one in lines])
        agree = agreement(joint, alone)
    capped = np.minimum(1.0, CAP_MM / np.maximum(np.linalg.norm(joint, axis=1), 1e-9))
    return joint * (agree + (1 - agree) * capped)[:, None]


# Shape only (oblique_shape_offsets): a turned photo's outline is trusted for its shape, not for its place.
SHAPE_CAP_MM = 2.0  # the most the dorsum's bulge is changed, anywhere
SHAPE_EDGE = 0.15  # the change fades to zero over this share of the nasion-tip chord, at each end
SHAPE_ONE_VIEW = 0.5  # with one usable turned photo its change counts this much
SHAPE_HIDDEN = 0.25  # a view is left out when its outline starts this share of the chord under the nasion
SHAPE_GRID = np.linspace(0.0, 1.0, 41)


def mesh_outline(camera, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """The head's own outline beside the nose in ``camera`` (``nose_side`` of its rendered silhouette)."""
    pixels, _ = project(camera, vertices)
    low, high = pixels.min(0), pixels.max(0)
    pad = CROP_MARGIN * float(max(high - low))
    corner = np.floor(low - pad).astype(int)
    size = np.ceil(high + pad).astype(int) - corner
    mask = np.zeros((size[1], size[0]), np.uint8)
    for triangle in np.round(pixels[faces] - corner).astype(np.int32):
        cv2.fillConvexPoly(mask, triangle, 1)
    return nose_side(mask > 0, camera, vertices, tuple(corner))


def chord_shape(line: np.ndarray, camera, vertices: np.ndarray, start_y: float):
    """How an outline bulges off its own chord, from its point at height ``start_y`` to its tip (the most
    outward point under the nasion): ``(mm at SHAPE_GRID, the outline's points, their chord share, the chord's
    outward normal, pixels per mm)``, or None."""
    (nasion, _), cam = project(camera, vertices[[NASION, TIP]])
    px = camera.focal_px / cam[1, 2]
    out = line[:, 0] * pointing(camera, vertices)
    nose = np.flatnonzero(line[:, 1] > nasion[1] + NOSE_FROM_MM * px)
    if len(nose) == 0:
        return None
    tip = int(nose[np.argmax(out[nose])])
    start = int(np.argmin(np.abs(line[: tip + 1, 1] - start_y)))
    if tip - start < MIN_POINTS:
        return None
    a, chord = line[start], line[tip] - line[start]
    normal = np.array([chord[1], -chord[0]]) / np.linalg.norm(chord)
    normal *= np.sign(normal[0] * pointing(camera, vertices)) or 1.0
    span = line[start : tip + 1]
    share = (span - a) @ chord / (chord @ chord)
    bulge = (span - a) @ normal / px
    order = np.argsort(share)
    return np.interp(SHAPE_GRID, share[order], bulge[order]), span, share, normal, px


def oblique_shape_offsets(
    vertices: np.ndarray, faces: np.ndarray, nose: np.ndarray, lines: list, config: OffsetConfig = OBLIQUE
) -> np.ndarray:
    """(V, 3) mm that give the dorsum the bulge each turned photo's outline has over its own nasion-tip chord
    (``oblique_lines``), keeping the nasion and the tip where they are: in each view the head's own outline,
    moved along its chord's normal by the photo's bulge minus its own (faded to zero at both ends, at most
    ``SHAPE_CAP_MM``), is the line its outline should lie on."""
    usable = []
    for camera, line, outward in lines:
        mesh = mesh_outline(camera, vertices, faces)
        if mesh is None:
            continue
        nasion, tip = project(camera, vertices[[NASION, TIP]])[0]
        start_y = max(nasion[1], line[0, 1], mesh[0, 1])
        if start_y - nasion[1] > SHAPE_HIDDEN * (tip[1] - nasion[1]):
            continue  # hair over the upper dorsum: no chord to compare
        photo = chord_shape(line, camera, vertices, start_y)
        own = chord_shape(mesh, camera, vertices, start_y)
        if photo is None or own is None:
            continue
        usable.append((camera, outward, photo[0] - own[0], own))
    if not usable:
        return np.zeros_like(vertices)
    weight = 1.0 if len(usable) > 1 else SHAPE_ONE_VIEW
    fade = np.clip(np.minimum(SHAPE_GRID, 1 - SHAPE_GRID) / SHAPE_EDGE, 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)
    targets = []
    for camera, outward, change, (_, span, share, normal, px) in usable:
        mm = np.clip(weight * change * fade, -SHAPE_CAP_MM, SHAPE_CAP_MM)
        targets.append((camera, span + np.interp(share, SHAPE_GRID, mm)[:, None] * px * normal, outward))
    offsets = region_offsets(vertices, faces, nose, dorsum_rows(vertices, nose), targets, config=config)
    size = np.linalg.norm(offsets, axis=1)
    return offsets * np.minimum(1.0, SHAPE_CAP_MM / np.maximum(size, 1e-9))[:, None]
