"""Head angles in degrees from MediaPipe's 4x4 facial transformation matrix.

MediaPipe camera space: x to the right of the photo, y up, z toward the viewer. The matrix turns the
canonical face (nose along +z, up along +y) into that space. Sign rules, the same as ``views.json``:

- ``yaw_deg`` is the view's azimuth. Negative: the person's right side faces the camera, the nose points
  to the right of the photo (``right45`` is about -45, ``right90`` about -90). Positive: the left side
  (``left45`` about +45). ``front`` is about 0.
- ``pitch_deg`` is positive when the nose points up (chin down), negative when the head looks down.
- ``roll_deg`` is positive when the head is tilted counterclockwise in the photo (the top of the head
  moves to the left of the photo).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def head_angles(transform: np.ndarray) -> tuple[float, float, float]:
    """``(yaw_deg, pitch_deg, roll_deg)`` of a 4x4 transform. The uniform scale in it is ignored."""
    rotation = np.asarray(transform, dtype=np.float64)[:3, :3]
    rotation = rotation / np.cbrt(abs(np.linalg.det(rotation)))
    # Intrinsic z, x, y: R = Rz(roll) Rx(pitch) Ry(yaw) with the right-hand rule about each camera axis.
    rz, rx, ry = Rotation.from_matrix(rotation).as_euler("ZXY", degrees=True)
    return float(-ry), float(-rx), float(rz)


def turn_between(first: np.ndarray, second: np.ndarray) -> float:
    """Degrees between the head rotations of two 4x4 transforms: 0 when both show the same view."""
    a, b = (np.asarray(t, dtype=np.float64)[:3, :3] for t in (first, second))
    a, b = (r / np.cbrt(abs(np.linalg.det(r))) for r in (a, b))
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))))


def camera_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """``(yaw_deg, pitch_deg, roll_deg)`` of a fitted camera: where it stands around the head.

    ``rotation`` turns the head frame of ``docs/ML_INTERFACE.md`` section 1 into camera axes (x right, y
    down, z forward). Yaw is the azimuth of ``views.json``, negative when the person's right side faces the
    camera. Pitch is the camera's elevation above the Frankfurt plane, positive from above. Roll is how far
    the head's +Y is turned in the image, positive counter-clockwise.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    toward = -rotation[2]  # from the head to the camera, in the head frame
    yaw = np.arctan2(toward[0], toward[2])
    pitch = np.arcsin(np.clip(toward[1], -1.0, 1.0))
    roll = np.arctan2(-rotation[0, 1], -rotation[1, 1])  # the head's +Y in the image, from straight up
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))
