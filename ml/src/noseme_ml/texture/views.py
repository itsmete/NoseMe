"""Which photos the texture may use: a photo must show the head where its camera says the head is.

The slot photos shape the head, so their cameras fit it. An extra photo or a video frame is posed afterwards
from its own landmarks, and those can be wrong: on a photo from below, with the head tipped far back, the
landmark model finds a face on the throat. Such a camera puts the head anywhere, and the bake would paint
the wall, the throat or the collar onto the face, and the hair would grow toward it.

``agreement`` measures it without landmarks: the head's vertices read the photo through its camera, and the
same vertices read the photos already trusted. Where both see a vertex, its brightness and its redness
must go up and down together (brows, eyes, nostrils, beard and hair are dark in every photo, lips red). A photo of the same head
from a camera that fits agrees well (0.6 to 0.9 on the team's photos, 0.3 on one in hard side light); a
camera that is off does not (about 0).
"""

from __future__ import annotations

import cv2
import numpy as np
import trimesh

LUMA = (0.299, 0.587, 0.114)
PX_PER_MM = 0.5  # the photos are compared this coarse: the fit is a few mm off, and so is a good camera
MIN_FACING = 0.35  # a vertex counts in a photo when its surface faces the camera at least this much (cos)
CELL_MM, BEHIND_MM = 6.0, 12.0  # a vertex this far behind the nearest one in its cell is hidden
MIN_COMMON = 150  # vertices two sides must share to be compared at all
AGREES = 0.3  # the correlation from which a photo's camera is believed


def vertex_normals(vertices_mm: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V, 3) unit normals of the closed head."""
    return np.asarray(trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals)


def coarse(rgb: np.ndarray, px_per_mm: float) -> tuple[np.ndarray, float]:
    """The photo's brightness and redness (h, w, 2) at about ``PX_PER_MM`` on the head, and its size
    against the photo's. ``px_per_mm`` is the photo's own scale on the head (focal length over distance). Made once
    per photo: every camera tried on it reads the same picture."""
    scale = min(1.0, PX_PER_MM / max(px_per_mm, 1e-6))
    height, width = rgb.shape[:2]
    size = max(8, round(width * scale)), max(8, round(height * scale))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.stack([small @ np.asarray(LUMA, np.float32), small[..., 0] - small[..., 1]], -1), size[0] / width


def read(picture: np.ndarray, scale: float, camera, vertices_mm: np.ndarray, normals: np.ndarray):
    """(V, 2) what each vertex reads in a ``coarse`` picture through ``camera``, and (V,) how much it
    counts there: 0 when it is outside the frame, turned away or hidden by the head, else cos^2."""
    cam = vertices_mm @ np.asarray(camera.rotation).T + np.asarray(camera.translation)
    depth = np.maximum(cam[:, 2], 1e-3)
    u = (cam[:, 0] / depth * camera.focal_px + camera.center_px[0]) * scale
    v = (cam[:, 1] / depth * camera.focal_px + camera.center_px[1]) * scale
    height, width = picture.shape[:2]
    rays = -cam / np.linalg.norm(cam, axis=1, keepdims=True).clip(1e-9)
    facing = ((normals @ np.asarray(camera.rotation).T) * rays).sum(1)
    inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1) & (cam[:, 2] > 0)
    # Hidden by a nearer part of the head: a depth buffer of the vertices themselves, in coarse cells.
    cell_px = max(1.0, CELL_MM * camera.focal_px * scale / float(np.median(depth)))
    cols = int(width / cell_px) + 2
    cell = (v.clip(0, height) / cell_px).astype(int) * cols + (u.clip(0, width) / cell_px).astype(int)
    nearest = np.full(cell.max() + 1, np.inf)
    np.minimum.at(nearest, cell[inside], depth[inside])
    weight = np.where(inside & (facing > MIN_FACING) & (depth <= nearest[cell] + BEHIND_MM), facing**2, 0.0)
    x, y = u.clip(0, width - 1.001), v.clip(0, height - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = picture[y0, x0] * (1 - fx) + picture[y0, x0 + 1] * fx
    bottom = picture[y0 + 1, x0] * (1 - fx) + picture[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy, weight


def _scale(camera) -> float:
    """A photo's pixels per mm on the head."""
    return camera.focal_px / max(float(np.linalg.norm(camera.translation)), 1.0)


def correlation(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> float:
    """The weighted correlation of two (V, C) readings, the mean over their C channels."""
    weight = weight[:, None]
    total = weight.sum()
    a, b = first - (weight * first).sum(0) / total, second - (weight * second).sum(0) / total
    spread = np.sqrt((weight * a * a).sum(0) * (weight * b * b).sum(0))
    return float(((weight * a * b).sum(0) / np.maximum(spread, 1e-12)).mean())


class Trusted:
    """What the head looks like in the photos whose cameras are known to fit (the slot photos)."""

    def __init__(self, vertices_mm: np.ndarray, faces: np.ndarray, photos: list, cameras: list):
        self.vertices, self.normals = np.asarray(vertices_mm, float), vertex_normals(vertices_mm, faces)
        total, weights = np.zeros((len(self.vertices), 2)), np.zeros(len(self.vertices))
        for rgb, camera in zip(photos, cameras, strict=True):
            shown, weight = read(*coarse(rgb, _scale(camera)), camera, self.vertices, self.normals)
            total += weight[:, None] * shown
            weights += weight
        self.weight = weights
        self.shown = total / np.maximum(weights, 1e-9)[:, None]

    def agreement(self, picture: np.ndarray, scale: float, camera, counted=None) -> float | None:
        """How well a photo (``coarse``) seen through ``camera`` agrees with the trusted photos, -1 to 1,
        or ``None`` when too little of the head is seen by both to tell. ``counted`` (V,) bool, if given:
        the vertices that take part."""
        shown, weight = read(picture, scale, camera, self.vertices, self.normals)
        common = np.minimum(weight, self.weight)
        if counted is not None:
            common = common * counted
        if (common > 0.1).sum() < MIN_COMMON:
            return None
        return correlation(shown, self.shown, common)

    def fits(self, rgb: np.ndarray, camera) -> bool:
        """Whether the photo shows the head where ``camera`` says. A photo that shares too little with the
        trusted ones to tell is given the benefit of the doubt."""
        score = self.agreement(*coarse(rgb, _scale(camera)), camera)
        return score is None or score >= AGREES


# Posing a photo from below without landmarks.
BELOW_PITCH = (-85.0, -32.5, 7.5)  # the camera's elevation tried, degrees: from, to, step
BELOW_YAW, BELOW_ROLL = (-20.0, 20.0, 10.0), (-15.0, 15.0, 7.5)
OUTLINE_SIDE = 96  # the head's outline is compared at this many pixels across
REFINED = 6  # the best coarse poses that are refined
STEPS = ((4.0, 6.0, 0.03), (2.0, 3.0, 0.015), (1.0, 1.5, 0.008), (0.5, 0.8, 0.004))  # degrees, mm, depth
FOUND = 0.45  # the agreement a pose found without landmarks needs: more than one that landmarks gave


def rotation_of(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """The camera rotation with these angles: the inverse of ``landmarks.pose.camera_angles``."""
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    forward = -np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    down = -np.array([0.0, 1.0, 0.0])
    down = down - (down @ forward) * forward
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    turned_right = np.cos(roll) * right + np.sin(roll) * down
    turned_down = np.cos(roll) * down - np.sin(roll) * right
    return np.stack([turned_right, turned_down, forward])


class _View:
    """A camera being tried: what ``read`` needs of one."""

    def __init__(self, rotation, translation, focal_px, center_px):
        self.rotation, self.translation = rotation, translation
        self.focal_px, self.center_px = focal_px, center_px


def pose_from_below(trusted: Trusted, below, rgb: np.ndarray, classes: np.ndarray, focal_px: float):
    """``(rotation, translation, agreement)`` of the camera of a photo taken from below, with the head
    tipped back, or ``None`` when the photo bears out no such pose.

    No landmark model finds a face from there. But the head's outline is clear (``classes`` (H, W): the
    segmenter's face and hair), and the head is known. So every camera below the chin is tried, coarsely:
    for each direction the head is put where it is as wide as the photo's head and its top is at the
    photo's. The best few, by the outline and by ``Trusted.agreement`` (the lips, the nostrils, the
    beard's edge and the jaw are in the slot photos too), are refined, first by both and then by the
    agreement alone: the outline says little about how far the head is tipped back. Only a pose whose
    agreement is at least ``FOUND`` counts.

    ``below`` (V,) bool: the neck and all under the jaw. It takes no part: with the head tipped back the
    neck is not where the head model has it."""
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
    # neck's skin the head's outline is neither right nor wrong.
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
        # The hull of the head's points: from below a head without its neck has no hollows to speak of,
        # and drawing every triangle takes forty times as long.
        hull = cv2.convexHull(np.round(np.stack([u, v], 1)).astype(np.int32))
        shown = cv2.fillConvexPoly(np.zeros(target.shape, np.uint8), hull, 1) > 0
        return float((shown & target).sum() / max(((shown & ~free) | target).sum(), 1))

    def agreement(pose: np.ndarray, picture: np.ndarray, scale: float) -> float:
        view = _View(rotation_of(*pose[:3]), pose[3:], focal_px, center)
        return trusted.agreement(picture, scale, view, head) or 0.0

    # Each direction: the head as wide as the photo's at its widest, its top at the photo's top.
    widths = target.sum(1)
    across = np.flatnonzero(target[int(widths.argmax())])
    photo_width = (across[-1] - across[0] + 1) / shrink
    photo_middle = (across[0] + across[-1] + 1) / 2 / shrink + left
    photo_top = np.flatnonzero(widths)[0] / shrink + top
    tried, picture = [], None
    for pitch in np.arange(BELOW_PITCH[0], BELOW_PITCH[1] + 0.1, BELOW_PITCH[2]):
        for yaw in np.arange(BELOW_YAW[0], BELOW_YAW[1] + 0.1, BELOW_YAW[2]):
            for roll in np.arange(BELOW_ROLL[0], BELOW_ROLL[1] + 0.1, BELOW_ROLL[2]):
                turned = vertices[head] @ rotation_of(yaw, pitch, roll).T
                depth = focal_px * (turned[:, 0].max() - turned[:, 0].min()) / photo_width
                shift_x = (photo_middle - center[0]) * depth / focal_px - turned[:, 0].mean()
                shift_y = (photo_top - center[1]) * depth / focal_px - turned[:, 1].min()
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
