"""Posing a photo of the head in profile without landmarks: a 90 degree slot photo, or an extra photo in
which no face was found.

No landmark model finds a face in a full profile, so the right90 and left90 photos were left out, and with
them the only photos that see the ears squarely (the 45 degree ones see them at a slant, a few mm off). The
head is known, and so is its outline in the photo (the segmenter's face and hair). So, as for a photo from
below (``views.pose_from_below``), every camera to the side of the head is tried coarsely: for each
direction and a few distances the head is put where it is about as wide as the photo's head and its top a
little under the photo's (the hair). The best few, by the outline and by ``Trusted.agreement`` (the cheek,
the ear, the jaw and the sideburn are in the 45 degree photos too), are refined, first by both and then by
the agreement alone, and only a pose whose agreement is at least ``views.FOUND`` counts.

The nose stage's profile camera (``nose.profile.profile_camera``) is not this one: it is held at exactly
90 degrees and only puts the midline from brow to chin on the photo's profile line, which says nothing
about where the ear is; a few degrees of yaw move the ear by a centimeter against the face.
"""

from __future__ import annotations

import cv2
import numpy as np

from noseme_ml.texture.views import FOUND, OUTLINE_SIDE, REFINED, STEPS, Trusted, _View, coarse, rotation_of

SIDE_YAW = (60.0, 100.0, 10.0)  # how far to the side the camera stands, degrees: from, to, step
SIDE_PITCH = (-20.0, 20.0, 10.0)  # its elevation
SIDE_ROLL = (-15.0, 15.0, 7.5)  # the head's tilt in the photo
DISTANCES = (0.85, 1.0, 1.15)  # the head's size in the photo is only roughly the photo's head: hair adds
LIFTS_MM = (0.0, 15.0, 30.0)  # and its top lies this far under the top of the photo's hair


def side_directions(sides=(-1.0, 1.0)) -> list[tuple[float, float, float]]:
    """(yaw, pitch, roll) of every camera to the side of the head tried: ``sides`` -1 for the person's
    right side (right90, yaw negative), 1 for the left."""
    return [
        (sign * yaw, pitch, roll)
        for sign in sides
        for yaw in np.arange(SIDE_YAW[0], SIDE_YAW[1] + 0.1, SIDE_YAW[2])
        for pitch in np.arange(SIDE_PITCH[0], SIDE_PITCH[1] + 0.1, SIDE_PITCH[2])
        for roll in np.arange(SIDE_ROLL[0], SIDE_ROLL[1] + 0.1, SIDE_ROLL[2])
    ]


def pose_from_side(
    trusted: Trusted, below, rgb: np.ndarray, classes: np.ndarray, focal_px: float, sides=(-1.0, 1.0)
):
    """``(rotation, translation, agreement)`` of the camera of a photo of the head from the side, or
    ``None`` when the photo bears out no such pose. ``below`` (V,) bool: the neck and all under the jaw,
    which take no part (the neck turns and bends on its own). ``sides``: which side of the head the camera
    may be on, -1 right and 1 left (a slot says which; an extra may be either)."""
    return pose_by_outline(trusted, below, rgb, classes, focal_px, side_directions(sides))


def pose_by_outline(
    trusted: Trusted, below, rgb: np.ndarray, classes: np.ndarray, focal_px: float, directions
):
    """The best camera among ``directions`` ((yaw, pitch, roll) in degrees) and the distances around each,
    refined: ``(rotation, translation, agreement)``, or ``None`` below ``FOUND``. See the module."""
    from noseme_ml.texture.segment import FACE_SKIN, HAIR

    height, width = classes.shape
    person = (classes == HAIR) | (classes == FACE_SKIN)
    rows, cols = np.flatnonzero(person.any(1)), np.flatnonzero(person.any(0))
    if len(rows) < 8 or len(cols) < 8:
        return None
    margin = 0.15 * max(rows[-1] - rows[0], cols[-1] - cols[0])
    left, top = max(cols[0] - margin, 0), max(rows[0] - margin, 0)
    right, bottom = min(cols[-1] + margin, width), min(rows[-1] + margin, height)
    shrink = OUTLINE_SIDE / max(right - left, bottom - top)
    size = int((right - left) * shrink) + 1, int((bottom - top) * shrink) + 1
    window = np.array([[shrink, 0, -left * shrink], [0, shrink, -top * shrink]])
    target = cv2.warpAffine(person.astype(np.uint8), window, size, flags=cv2.INTER_AREA) > 0
    # Where the segmenter ends the face and begins the neck is not where the head model does: on the
    # neck's skin and on clothes the head's outline is neither right nor wrong.
    free = cv2.warpAffine((classes > 0).astype(np.uint8), window, size, flags=cv2.INTER_AREA) > 0
    center = (width / 2, height / 2)
    vertices, head = trusted.vertices, ~np.asarray(below, bool)

    def outline(rotation: np.ndarray, translation: np.ndarray) -> float:
        """The share of the head's and the photo's outlines that they have in common."""
        cam = vertices[head] @ rotation.T + translation
        if cam[:, 2].min() < 10:
            return 0.0
        u = (cam[:, 0] / cam[:, 2] * focal_px + center[0] - left) * shrink
        v = (cam[:, 1] / cam[:, 2] * focal_px + center[1] - top) * shrink
        hull = cv2.convexHull(np.round(np.stack([u, v], 1)).astype(np.int32))
        shown = cv2.fillConvexPoly(np.zeros(target.shape, np.uint8), hull, 1) > 0
        return float((shown & target).sum() / max(((shown & ~free) | target).sum(), 1))

    def agreement(pose: np.ndarray, picture: np.ndarray, scale: float) -> float:
        view = _View(rotation_of(*pose[:3]), pose[3:], focal_px, center)
        return trusted.agreement(picture, scale, view, head) or 0.0

    widths = target.sum(1)
    across = np.flatnonzero(target[int(widths.argmax())])
    photo_width = (across[-1] - across[0] + 1) / shrink
    photo_middle = (across[0] + across[-1] + 1) / 2 / shrink + left
    photo_top = np.flatnonzero(widths)[0] / shrink + top
    tried, picture = [], None
    for yaw, pitch, roll in directions:
        turned = vertices[head] @ rotation_of(yaw, pitch, roll).T
        for factor in DISTANCES:
            depth = factor * focal_px * (turned[:, 0].max() - turned[:, 0].min()) / photo_width
            shift_x = (photo_middle - center[0]) * depth / focal_px - turned[:, 0].mean()
            for lift in LIFTS_MM:
                shift_y = (photo_top - center[1]) * depth / focal_px - turned[:, 1].min() + lift
                pose = np.array([yaw, pitch, roll, shift_x, shift_y, depth - np.median(turned[:, 2])])
                if picture is None:  # all directions put the head about as far away
                    picture = coarse(rgb, focal_px / pose[5])
                both = outline(rotation_of(yaw, pitch, roll), pose[3:]) + agreement(pose, *picture)
                tried.append((both, pose))
    tried.sort(key=lambda item: -item[0])

    best = None
    for _, pose in tried[:REFINED]:
        for with_outline in (True, False):

            def score(pose: np.ndarray, with_outline=with_outline) -> float:
                value = agreement(pose, *picture)
                return value + outline(rotation_of(*pose[:3]), pose[3:]) if with_outline else value

            value = score(pose)
            for turn, shift, deeper in STEPS:
                steps = np.array([turn, turn, turn, shift, shift, deeper * pose[5]])
                for _ in range(3):  # each number a step up or down while that is better
                    moved = False
                    for i in range(6):
                        for sign in (1.0, -1.0):
                            other = pose.copy()
                            other[i] += sign * steps[i]
                            if (new_value := score(other)) > value:
                                pose, value, moved = other, new_value, True
                                break
                    if not moved:
                        break
        if best is None or value > best[2]:
            best = rotation_of(*pose[:3]), pose[3:].copy(), value
    return best if best is not None and best[2] >= FOUND else None
