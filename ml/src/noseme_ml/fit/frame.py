"""The contract head frame (docs/ML_INTERFACE.md section 1) for a fitted FLAME head.

Origin: midpoint of the two tragion points. X: from the right tragion to the left one, so +X is the
person's left. The Frankfurt plane, through both tragions and the lower rim of the eyes, is the XZ plane.
Z looks forward, Y is up.

The anatomical points are picked once on the FLAME template, by rule, and stored as numbers: the tragion is
the front edge of the ear at 45 percent of the ear's height from the top (where the canal opens), the lower
rim of the eye is the MediaPipe lower eyelid point moved down by ``ORBITALE_DROP_MM`` (the lid margin sits
about 8 mm above the bony rim). Both are approximations to be checked by eye on a render.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ORBITALE_DROP_MM = 8.0


@dataclass(frozen=True)
class Anchors:
    """The four points that define the frame. Defaults are for the FLAME template."""

    tragion_left: int = 560  # FLAME vertex numbers, +X side and -X side
    tragion_right: int = 1935
    lid_left: int = 374  # MediaPipe landmark numbers of the lower eyelids
    lid_right: int = 145


DEFAULT_ANCHORS = Anchors()


def head_frame(
    vertices: np.ndarray, lid_left: np.ndarray, lid_right: np.ndarray, anchors: Anchors = DEFAULT_ANCHORS
) -> tuple[np.ndarray, np.ndarray]:
    """Rotation ``R`` (rows are the frame's X, Y, Z axes) and origin ``o`` so that ``p_frame = R (p - o)``."""
    left, right = vertices[anchors.tragion_left], vertices[anchors.tragion_right]
    origin = (left + right) / 2
    x = (left - right) / np.linalg.norm(left - right)
    lids = (lid_left + lid_right) / 2

    def forward_axis(target: np.ndarray) -> np.ndarray:
        forward = target - origin
        z = forward - (forward @ x) * x
        return z / np.linalg.norm(z)

    up = np.cross(
        forward_axis(lids), x
    )  # first guess of "up", to say which way the lid margin is above the rim
    z = forward_axis(lids - ORBITALE_DROP_MM * up)
    return np.stack([x, np.cross(z, x), z]), origin
