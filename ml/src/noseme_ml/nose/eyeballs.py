"""The eyeballs, moved to where the front photo shows the irises.

The texture paints each iris on the point of its eyeball that faces the front camera: a front photo looks
into the camera. The fit places the eyeballs with the whole head, not by the irises, and on five heads its
eyeballs stood 0.6 to 2.9 mm nearer the nose than the photo's irises (9 of 10 eyes): the painted eyes read
as crossed. Here each eyeball moves as a whole, across the front camera's view, until that point lies on the
photo's iris center. The eyelid step comes after it and puts the lid lines back on the photo's, resting on
the moved eyeballs.

Only the eyeballs move (``CARRY_SOCKET`` off). Moving the socket and lids along with them, fading out toward
the edge of the eye region, cost 0.036 mm of NoW's face error (18 people with 3D scans, SMIRK+VGGT heads,
scaled: 0.861 against 0.824 with the eyeballs alone, the nose unchanged): the skin around the eyes is where
the fit put it, only the eyeballs were off.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.nose.profile import project
from noseme_ml.nose.refine import OffsetConfig, region_of

IRIS_CENTERS = (468, 473)  # MediaPipe: the iris center of each eye
MAX_MM = 3.0  # an eyeball moves no farther than this
SOCKET = OffsetConfig(grow_rings=2, fade_rings=2)  # the eye region, as the eyelid step takes it
CARRY_SOCKET = False  # True: the socket and lids move with the eyeball, fading out over SOCKET (the old way)


def eyeball_offsets(
    vertices: np.ndarray,
    faces: np.ndarray,
    eye_region: np.ndarray,
    balls: list[np.ndarray],
    camera,
    landmarks_px: np.ndarray,
) -> np.ndarray:
    """Offsets ``(V, 3)`` mm: one move for every vertex of an eyeball, zero elsewhere (with ``CARRY_SOCKET``,
    the same move fading to zero over the rest of ``eye_region``, a vertex mask). ``balls`` are the eyeballs'
    vertex numbers, ``camera`` and ``landmarks_px`` (MediaPipe's own numbering, with the irises) the front
    photo's. Without iris points nothing moves."""
    offsets = np.zeros_like(vertices)
    if len(landmarks_px) <= max(IRIS_CENTERS):
        return offsets
    irises = np.asarray(landmarks_px, dtype=np.float64)[list(IRIS_CENTERS), :2]
    eye = -camera.rotation.T @ camera.translation  # the camera's center in the head frame
    region, fade = region_of(eye_region, faces, SOCKET)
    centers = np.stack([vertices[ball].mean(0) for ball in balls])
    mine = np.linalg.norm(vertices[region, None] - centers, axis=2).argmin(1)  # each vertex's own eyeball
    for i, (ball, center) in enumerate(zip(balls, centers, strict=True)):
        radius = np.linalg.norm(vertices[ball] - center, axis=1).mean()
        toward = (eye - center) / np.linalg.norm(eye - center)
        pixel, cam = project(camera, (center + radius * toward)[None])
        iris = irises[np.linalg.norm(irises - pixel[0], axis=1).argmin()]
        across = np.append((iris - pixel[0]) * cam[0, 2] / camera.focal_px, 0.0)  # mm, in the camera's frame
        move = camera.rotation.T @ across
        move = move * min(1.0, MAX_MM / max(np.linalg.norm(move), 1e-9))
        if CARRY_SOCKET:
            offsets[region[mine == i]] = fade[mine == i, None] * move
        offsets[ball] = move
    return offsets
