"""The head's midline against a photo's profile line: distances, and the camera of a profile photo.

Seen from the side, the outline of a face from brow to chin is its midline (the dorsum is so round that a
view 20 degrees off a true profile moves the outline by under half a millimeter). So the fitted head's
midline vertices, projected, should lie on the photo's profile line. The profile photo has no landmarks, so
its camera comes from that same match: four numbers (turn in the image plane, shift, distance) that put the
midline from brow to chin on the line.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

MIDLINE_MM = 1.0  # a template vertex this close to x = 0 is on the midline (the next ones are 1.5 mm out)
STARTS_RAD = (0.0, -0.25, 0.25)  # in-plane turns the camera search starts from
ROBUST_MM = 2.0  # where the camera search stops trusting a midline point (the nose may be wrong)


def midline(template: np.ndarray) -> np.ndarray:
    """Vertex numbers on the midline of the FLAME template (mm, its own frame)."""
    return np.flatnonzero(np.abs(template[:, 0]) < MIDLINE_MM)


def project(camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels ``(N, 2)`` and camera-space points ``(N, 3)`` of head-frame ``points`` (mm)."""
    cam = points @ camera.rotation.T + camera.translation
    return cam[:, :2] / cam[:, 2:3] * camera.focal_px + camera.center_px, cam


def line_distance(
    pixels: np.ndarray, line: np.ndarray, outward: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance (px) of each pixel to the line, positive outside the face; the line's outward normal there;
    and whether the nearest line point is an inner one. A pixel past the line's end gets its plain distance
    to that end, and is not inner: it has nothing to be compared with. ``outward`` (2,), if given, is the
    side of the line the face is not on; else the side the line bulges to."""
    tangent = np.gradient(line, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-9)
    bulge = line.mean(0) - (line[0] + line[-1]) / 2  # the nose is outside the brow-to-chin chord
    outward = bulge if outward is None else np.asarray(outward, float)
    normal *= np.sign((normal * outward).sum(1).mean()) or 1.0
    nearest = cKDTree(line).query(pixels)[1]
    gap = pixels - line[nearest]
    inner = (nearest > 1) & (nearest < len(line) - 2)
    return (
        np.where(inner, (gap * normal[nearest]).sum(1), np.linalg.norm(gap, axis=1)),
        normal[nearest],
        inner,
    )


def on_outline(pixels: np.ndarray, rows: np.ndarray, normal: np.ndarray, reach: float) -> np.ndarray:
    """Which of the vertices ``rows`` are on the head's outline: no vertex within ``2 * reach`` pixels
    sticks out past them, along ``normal``, by more than a fifth of ``reach``. Lips' insides, a columella
    behind the wings and the like are not."""
    close = cKDTree(pixels).query_ball_point(pixels[rows], 2 * reach)
    ahead = [
        ((pixels[near] - pixels[row]) @ n).max() for near, row, n in zip(close, rows, normal, strict=True)
    ]
    return np.array(ahead) < reach / 5


def side_rotation(azimuth_deg: float) -> np.ndarray:
    """Head-to-camera rotation of a camera at ``azimuth_deg`` around the head (``fit.camera.look_at``)."""
    az = np.radians(azimuth_deg)
    z = -np.array([np.sin(az), 0.0, np.cos(az)])
    y = np.array([0.0, -1.0, 0.0])
    return np.stack([np.cross(y, z), y, z])


def profile_camera(vertices: np.ndarray, rows: np.ndarray, line: np.ndarray, reference):
    """The camera that puts the midline vertices ``rows`` (brow to chin) on the photo's profile ``line``.

    ``reference`` is a fitted camera of the same capture: its focal length, image center and distance are
    the start. Returns the camera (same type) and the robust mean distance left, in mm.
    """
    points = vertices[rows]
    facing = np.sign(line[:, 0].mean() - (line[0, 0] + line[-1, 0]) / 2) or 1.0  # the nose bulges that way
    azimuth = 90.0 if side_rotation(90.0)[0, 2] * facing > 0 else -90.0
    base, depth = side_rotation(azimuth), float(reference.translation[2])
    mm_per_px = depth / reference.focal_px
    tip_px = line[np.argmax(line[:, 0] * facing)]  # the nose tip: the line's most forward point
    tip = points[np.argmax(points[:, 2])]

    def camera(p):
        turn = np.array([[np.cos(p[0]), -np.sin(p[0]), 0], [np.sin(p[0]), np.cos(p[0]), 0], [0, 0, 1]])
        return replace(
            reference, rotation=turn @ base, translation=np.array([p[1], p[2], depth * np.exp(p[3])])
        )

    def residual(p, use):
        distance = line_distance(project(camera(p), points[use])[0], line)[0]
        return np.r_[distance * mm_per_px / ROBUST_MM, p[3] / 0.1]  # the fit's distance is a prior

    def search(use):
        best = None
        for turn in STARTS_RAD:
            start = np.array([turn, 0.0, 0.0, 0.0])
            start[1:3] = (tip_px - project(camera(start), tip[None])[0][0]) * mm_per_px
            found = least_squares(
                residual, start, loss="soft_l1", x_scale=(0.05, 2.0, 2.0, 0.02), max_nfev=60, args=(use,)
            )
            if best is None or found.cost < best.cost:
                best = found
        return best.x

    def outline(p):  # the rows that are on the head's outline from this camera, and their distances
        pixels = project(camera(p), vertices)[0]
        distance, normal, inner = line_distance(pixels[rows], line)
        return inner & on_outline(pixels, rows, normal, 2.0 / mm_per_px), distance

    everything = np.ones(len(rows), bool)
    found = search(outline(search(everything))[0])  # again, without the lips' insides and the like
    use, distance = outline(found)
    left = float(np.median(np.abs(distance[use]))) * mm_per_px if use.any() else np.inf
    return replace(camera(found), azimuth_deg=azimuth, rmse_px=left / mm_per_px), left
