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

It is fast, a few tenths of a second a photo: the cameras are tried many at once (``_Judge``: the
agreement of a whole batch of cameras in one pass), on a fixed share of the vertices (``SAMPLES``) while
searching and on all of them for the last steps; the outline is that of the head's convex hull, a few
hundred of its vertices. One camera at a time on every vertex took 3 s a photo.

The nose stage's profile camera (``nose.profile.profile_camera``) is not this one: it is held at exactly
90 degrees and only puts the midline from brow to chin on the photo's profile line, which says nothing
about where the ear is; a few degrees of yaw move the ear by a centimeter against the face.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.spatial import ConvexHull

from noseme_ml.texture.views import (
    BEHIND_MM,
    CELL_MM,
    FOUND,
    MIN_COMMON,
    MIN_FACING,
    OUTLINE_SIDE,
    REFINED,
    STEPS,
    Trusted,
    _View,
    coarse,
    rotation_of,
)

SLOT_YAW = (70.0, 110.0, 10.0)  # how far to the side a 90 degree slot's camera stands, degrees: from, to, by
SIDE_YAW = (60.0, 110.0, 10.0)  # and an extra's, which may be either side
SIDE_PITCH = (-20.0, 20.0, 10.0)  # its elevation
SIDE_ROLL = (-15.0, 15.0, 7.5)  # the head's tilt in the photo
DISTANCES = (0.85, 1.0, 1.15)  # the head's size in the photo is only roughly the photo's head: hair adds
LIFTS_MM = (0.0, 15.0, 30.0)  # and its top lies this far under the top of the photo's hair
SAMPLES = 1200  # vertices that read the photo while searching (of about 4000 above the jaw)
MOVES = 4  # steps of each size a camera takes while that is better
EXACT = 2  # the best cameras that take the last steps on every vertex
# Seeded by the nose stage's profile camera (the face's midline on the photo's profile line), a camera is
# tried and refined only this near it: degrees each way, mm across, and a share of its distance.
SEED_TURN, SEED_MM, SEED_DEPTH = 15.0, 15.0, 0.1


def side_directions(sides=(-1.0, 1.0), yaws=None) -> list[tuple[float, float, float]]:
    """(yaw, pitch, roll) of every camera to the side of the head tried: ``sides`` -1 for the person's
    right side (right90, yaw negative), 1 for the left. ``yaws`` (from, to, step): around 90 degrees for
    one side (a slot), wider for both (an extra)."""
    yaws = yaws or (SLOT_YAW if len(sides) == 1 else SIDE_YAW)
    return [
        (sign * yaw, pitch, roll)
        for sign in sides
        for yaw in np.arange(yaws[0], yaws[1] + 0.1, yaws[2])
        for pitch in np.arange(SIDE_PITCH[0], SIDE_PITCH[1] + 0.1, SIDE_PITCH[2])
        for roll in np.arange(SIDE_ROLL[0], SIDE_ROLL[1] + 0.1, SIDE_ROLL[2])
    ]


def rotations_of(angles: np.ndarray) -> np.ndarray:
    """(K, 3, 3) ``views.rotation_of`` of (K, 3) yaw, pitch, roll in degrees, all at once."""
    yaw, pitch, roll = np.radians(np.asarray(angles, float)).T
    forward = -np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], 1)
    down = np.broadcast_to(np.array([0.0, -1.0, 0.0]), forward.shape)
    down = down - (down * forward).sum(1, keepdims=True) * forward
    down = down / np.linalg.norm(down, axis=1, keepdims=True)
    right = np.cross(down, forward)
    cos, sin = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return np.stack([cos * right + sin * down, cos * down - sin * right, forward], 1)


class _Judge:
    """``Trusted.agreement`` of many cameras at once (``views.read`` and ``views.correlation`` in one
    batch), on the vertices ``keep`` (indices) of a ``coarse`` picture."""

    def __init__(self, trusted: Trusted, keep, picture: np.ndarray, scale: float, focal_px: float, center):
        def tensor(x):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)

        self.vertices, self.normals = tensor(trusted.vertices[keep]), tensor(trusted.normals[keep])
        self.weight, self.shown = tensor(trusted.weight[keep]), tensor(trusted.shown[keep])
        self.picture = tensor(picture)
        self.scale, self.focal, self.center = scale, float(focal_px), center
        self.needed = MIN_COMMON * len(keep) / max(len(trusted.vertices), 1)

    def __call__(self, poses: np.ndarray) -> np.ndarray:
        """(K,) the agreement of (K, 6) cameras (yaw, pitch, roll, translation); 0 where too little of the
        head is seen by both to tell."""
        rotation = torch.as_tensor(rotations_of(poses[:, :3]), dtype=torch.float32)
        cam = torch.einsum("nj,kij->kni", self.vertices, rotation) + torch.as_tensor(
            poses[:, None, 3:], dtype=torch.float32
        )
        depth = cam[..., 2].clamp_min(1e-3)
        u = (cam[..., 0] / depth * self.focal + self.center[0]) * self.scale
        v = (cam[..., 1] / depth * self.focal + self.center[1]) * self.scale
        height, width = self.picture.shape[:2]
        rays = -cam / cam.norm(dim=2, keepdim=True).clamp_min(1e-9)
        facing = (torch.einsum("nj,kij->kni", self.normals, rotation) * rays).sum(2)
        inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1) & (cam[..., 2] > 0)
        # Hidden by a nearer part of the head: each camera's depth buffer of the vertices, in coarse cells.
        cell_px = (CELL_MM * self.focal * self.scale / depth.median(1).values).clamp_min(1.0)[:, None]
        cols = (width / cell_px).floor() + 2
        cell = ((v.clamp(0, height) / cell_px).floor() * cols + (u.clamp(0, width) / cell_px).floor()).long()
        cell = cell + (int(cell.max()) + 1) * torch.arange(len(poses))[:, None]
        nearest = torch.full((int(cell.max()) + 1,), float("inf"))
        nearest = nearest.scatter_reduce(0, cell[inside], depth[inside], "amin")
        seen = inside & (facing > MIN_FACING) & (depth <= nearest[cell] + BEHIND_MM)
        weight = torch.where(seen, facing**2, 0.0)
        x, y = u.clamp(0, width - 1.001), v.clamp(0, height - 1.001)
        x0, y0 = x.long(), y.long()
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        p = self.picture
        top = p[y0, x0] * (1 - fx) + p[y0, x0 + 1] * fx
        bottom = p[y0 + 1, x0] * (1 - fx) + p[y0 + 1, x0 + 1] * fx
        shown = top * (1 - fy) + bottom * fy  # (K, n, 2)
        common = torch.minimum(weight, self.weight)[..., None]
        total = common.sum(1, keepdim=True).clamp_min(1e-12)
        a = shown - (common * shown).sum(1, keepdim=True) / total
        b = self.shown - (common * self.shown).sum(1, keepdim=True) / total
        spread = ((common * a * a).sum(1) * (common * b * b).sum(1)).sqrt()
        value = ((common * a * b).sum(1) / spread.clamp_min(1e-12)).mean(1)
        enough = (common[..., 0] > 0.1).sum(1) >= self.needed
        return torch.where(enough, value, 0.0).double().numpy()


def pose_from_side(
    trusted: Trusted,
    below,
    rgb: np.ndarray,
    classes: np.ndarray,
    focal_px: float,
    sides=(-1.0, 1.0),
    seed=None,
):
    """``(rotation, translation, agreement)`` of the camera of a photo of the head from the side, or
    ``None`` when the photo bears out no such pose. ``below`` (V,) bool: the neck and all under the jaw,
    which take no part (the neck turns and bends on its own). ``sides``: which side of the head the camera
    may be on, -1 right and 1 left (a slot says which; an extra may be either).

    ``seed`` (rotation, translation), if known: the nose stage's profile camera, which puts the face's
    midline on the photo's profile line. The search then stays near it (``SEED_TURN``, ``SEED_MM``). Without
    it, on a head with much hair, the outline and the agreement put the fitted ear on the photo's ear with
    the whole head 20 to 40 mm too far back and turned 20 degrees too far: the nose on the eye."""
    if seed is None:
        return pose_by_outline(trusted, below, rgb, classes, focal_px, side_directions(sides))
    from noseme_ml.landmarks.pose import camera_angles

    yaw, pitch, roll = camera_angles(np.asarray(seed[0]))
    turns = np.arange(-SEED_TURN + 5.0, SEED_TURN - 4.9, 5.0)
    directions = [(yaw + a, pitch + b, roll + c) for a in turns for b in (-10.0, 0.0, 10.0) for c in turns]
    return pose_by_outline(trusted, below, rgb, classes, focal_px, directions, np.asarray(seed[1], float))


def pose_by_outline(
    trusted: Trusted, below, rgb: np.ndarray, classes: np.ndarray, focal_px: float, directions, near=None
):
    """The best camera among ``directions`` ((yaw, pitch, roll) in degrees) and the distances around each,
    refined: ``(rotation, translation, agreement)``, or ``None`` below ``FOUND``. See the module. ``near``
    (3,): the translation of a seed camera (``pose_from_side``); every direction starts there instead, and
    no camera leaves its neighborhood."""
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
    head = ~np.asarray(below, bool)
    points = trusted.vertices[head]
    hull = points[ConvexHull(points).vertices]  # the head's outline in any photo is the outline of these
    middle = points.mean(0)

    def outlines(poses: np.ndarray) -> np.ndarray:
        """(K,) the share of the head's and the photo's outlines that they have in common."""
        cam = np.einsum("nj,kij->kni", hull, rotations_of(poses[:, :3])) + poses[:, None, 3:]
        out = np.zeros(len(poses))
        for k, c in enumerate(cam):
            if c[:, 2].min() < 10:
                continue
            u = (c[:, 0] / c[:, 2] * focal_px + center[0] - left) * shrink
            v = (c[:, 1] / c[:, 2] * focal_px + center[1] - top) * shrink
            corners = cv2.convexHull(np.round(np.stack([u, v], 1)).astype(np.int32))
            shown = cv2.fillConvexPoly(np.zeros(target.shape, np.uint8), corners, 1) > 0
            out[k] = (shown & target).sum() / max(((shown & ~free) | target).sum(), 1)
        return out

    widths = target.sum(1)
    across = np.flatnonzero(target[int(widths.argmax())])
    photo_width = (across[-1] - across[0] + 1) / shrink
    photo_middle = (across[0] + across[-1] + 1) / 2 / shrink + left
    photo_top = np.flatnonzero(widths)[0] / shrink + top
    poses = []
    for yaw, pitch, roll in directions:
        rotation = rotation_of(yaw, pitch, roll)
        turned, turned_middle = hull @ rotation.T, middle @ rotation.T
        for factor in DISTANCES:
            depth = factor * focal_px * (turned[:, 0].max() - turned[:, 0].min()) / photo_width
            shift_x = (photo_middle - center[0]) * depth / focal_px - turned_middle[0]
            for lift in LIFTS_MM:
                shift_y = (photo_top - center[1]) * depth / focal_px - turned[:, 1].min() + lift
                poses.append([yaw, pitch, roll, shift_x, shift_y, depth - turned_middle[2]])
    poses = np.array(poses)
    low, high = np.full(6, -np.inf), np.full(6, np.inf)
    if near is not None:
        poses = np.array([[*direction, *near] for direction in directions])
        middle_pose = np.r_[np.mean(directions, 0), near]
        reach = np.r_[SEED_TURN, SEED_TURN, SEED_TURN, SEED_MM, SEED_MM, SEED_DEPTH * near[2]]
        low, high = middle_pose - reach, middle_pose + reach
    picture, scale = coarse(rgb, focal_px / poses[0, 5])  # all directions put the head about as far away
    every = np.flatnonzero(head)
    some = np.sort(np.random.default_rng(0).choice(every, min(SAMPLES, len(every)), replace=False))
    judge = _Judge(trusted, some, picture, scale, focal_px, center)

    def both(poses: np.ndarray) -> np.ndarray:
        return outlines(poses) + judge(poses)

    def climb(poses: np.ndarray, values: np.ndarray, score, levels) -> tuple[np.ndarray, np.ndarray]:
        """Each camera moves by the step of each size, up or down in one of its six numbers, that is best,
        while that is better than where it is: all cameras and all their steps scored in one batch."""
        for turn, shift, deeper in levels:
            steps = np.diag([turn, turn, turn, shift, shift, 0.0])
            steps = np.concatenate([steps, -steps])  # (12, 6)
            for _ in range(MOVES):
                tries = poses[:, None] + steps
                tries[:, 5, 5], tries[:, 11, 5] = poses[:, 5] * (1 + deeper), poses[:, 5] * (1 - deeper)
                tries = tries.clip(low, high)
                new = score(tries.reshape(-1, 6)).reshape(len(poses), len(steps))
                best = new.argmax(1)
                better = new[np.arange(len(poses)), best] > values
                if not better.any():
                    break
                poses[better] = tries[better, best[better]]
                values[better] = new[better, best[better]]
        return poses, values

    scores = both(poses)
    order = np.argsort(-scores)[:REFINED]
    poses, values = climb(poses[order].copy(), scores[order], both, STEPS)
    poses, values = climb(poses, judge(poses), judge, STEPS)
    order = np.argsort(-values)[:EXACT]
    exact = _Judge(trusted, every, picture, scale, focal_px, center)
    poses, values = climb(poses[order].copy(), exact(poses[order]), exact, STEPS)
    pose = poses[int(values.argmax())]
    rotation = rotation_of(*pose[:3])
    agreement = trusted.agreement(picture, scale, _View(rotation, pose[3:], focal_px, center), head) or 0.0
    return (rotation, pose[3:].copy(), agreement) if agreement >= FOUND else None
