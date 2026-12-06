"""Which photos the texture may use: a photo must show the head where its camera says the head is.

The slot photos shape the head, so their cameras fit it. An extra photo or a video frame is posed afterwards
from its own landmarks, and those can be wrong: on a photo from below, with the head tipped far back, the
landmark model finds a face on the throat. Such a camera puts the head anywhere, and the bake would paint
the wall, the throat or the collar onto the face, and the hair would grow toward it.

``agreement`` measures it without landmarks: the head's vertices read the photo through its camera, and the
same vertices read the photos already trusted. Where both see a vertex the brightness must go up and down
together (brows, eyes, lips, nostrils, beard and hair are dark in every photo). A photo of the same head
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


def coarse(rgb: np.ndarray, camera) -> tuple[np.ndarray, float]:
    """The photo's brightness (h, w) in 0..1 at about ``PX_PER_MM`` on the head, and its size against the
    photo's. Made once per photo: every camera tried on it reads the same picture."""
    depth = float(np.linalg.norm(camera.translation))
    scale = min(1.0, PX_PER_MM / max(camera.focal_px / max(depth, 1.0), 1e-6))
    height, width = rgb.shape[:2]
    size = max(8, round(width * scale)), max(8, round(height * scale))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return small @ np.asarray(LUMA, np.float32), size[0] / width


def read(picture: np.ndarray, scale: float, camera, vertices_mm: np.ndarray, normals: np.ndarray):
    """(V,) the brightness each vertex reads in a ``coarse`` picture through ``camera``, and (V,) how much
    it counts there: 0 when it is outside the frame, turned away or hidden by the head, else cos^2."""
    cam = vertices_mm @ np.asarray(camera.rotation).T + np.asarray(camera.translation)
    depth = np.maximum(cam[:, 2], 1e-3)
    u = (cam[:, 0] / depth * camera.focal_px + camera.center_px[0]) * scale
    v = (cam[:, 1] / depth * camera.focal_px + camera.center_px[1]) * scale
    height, width = picture.shape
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
    fx, fy = x - x0, y - y0
    top = picture[y0, x0] * (1 - fx) + picture[y0, x0 + 1] * fx
    bottom = picture[y0 + 1, x0] * (1 - fx) + picture[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy, weight


def correlation(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> float:
    """The weighted correlation of two (V,) brightnesses."""
    total = weight.sum()
    a, b = first - (weight * first).sum() / total, second - (weight * second).sum() / total
    spread = np.sqrt((weight * a * a).sum() * (weight * b * b).sum())
    return float((weight * a * b).sum() / spread) if spread > 1e-12 else 0.0


class Trusted:
    """What the head looks like in the photos whose cameras are known to fit (the slot photos)."""

    def __init__(self, vertices_mm: np.ndarray, faces: np.ndarray, photos: list, cameras: list):
        self.vertices, self.normals = np.asarray(vertices_mm, float), vertex_normals(vertices_mm, faces)
        total, weights = np.zeros(len(self.vertices)), np.zeros(len(self.vertices))
        for rgb, camera in zip(photos, cameras, strict=True):
            brightness, weight = read(*coarse(rgb, camera), camera, self.vertices, self.normals)
            total += weight * brightness
            weights += weight
        self.weight = weights
        self.brightness = total / np.maximum(weights, 1e-9)

    def agreement(self, picture: np.ndarray, scale: float, camera) -> float | None:
        """How well a photo (``coarse``) seen through ``camera`` agrees with the trusted photos, -1 to 1,
        or ``None`` when too little of the head is seen by both to tell."""
        brightness, weight = read(picture, scale, camera, self.vertices, self.normals)
        common = np.minimum(weight, self.weight)
        if (common > 0.1).sum() < MIN_COMMON:
            return None
        return correlation(brightness, self.brightness, common)

    def fits(self, rgb: np.ndarray, camera) -> bool:
        """Whether the photo shows the head where ``camera`` says. A photo that shares too little with the
        trusted ones to tell is given the benefit of the doubt."""
        score = self.agreement(*coarse(rgb, camera), camera)
        return score is None or score >= AGREES
