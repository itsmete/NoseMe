"""The head's midline against a photo's profile line: projection, distances, what is on the outline.

Seen from the side, the outline of a face from brow to chin is its midline (the dorsum is so round that a
view 20 degrees off a true profile moves the outline by under half a millimeter). So the fitted head's
midline vertices, projected, should lie on the photo's profile line.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

MIDLINE_MM = 1.0  # a template vertex this close to x = 0 is on the midline (the next ones are 1.5 mm out)


def midline(template: np.ndarray) -> np.ndarray:
    """Vertex numbers on the midline of the FLAME template (mm, its own frame)."""
    return np.flatnonzero(np.abs(template[:, 0]) < MIDLINE_MM)


def project(camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels ``(N, 2)`` and camera-space points ``(N, 3)`` of head-frame ``points`` (mm)."""
    cam = points @ camera.rotation.T + camera.translation
    return cam[:, :2] / cam[:, 2:3] * camera.focal_px + camera.center_px, cam


def line_distance(pixels: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance (px) of each pixel to the line, positive outside the face; the line's outward normal there;
    and whether the nearest line point is an inner one. A pixel past the line's end gets its plain distance
    to that end, and is not inner: it has nothing to be compared with."""
    tangent = np.gradient(line, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-9)
    bulge = line.mean(0) - (line[0] + line[-1]) / 2  # the nose is outside the brow-to-chin chord
    normal *= np.sign((normal * bulge).sum(1).mean()) or 1.0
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
