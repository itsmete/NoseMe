"""Which extras and video frames a job uses: at most ``max_extra_views``, spread over yaw and pitch.

Each view costs the texture bake time and GPU memory, and many of them show what another already shows.
The pick starts from the slot photos and takes, one at a time, the view that is farthest in angle from
everything taken so far, so the views cover the head evenly. Among views that are close to that one
(``close_view_deg``) the sharpest is taken: sharpness decides only between views that show the same thing,
and a view beside one already taken never stands in.
A view from below is taken first when there is one, since it alone shows the nostrils.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.qc.settings import SETTINGS, QCSettings


def _directions(angles) -> np.ndarray:
    """Unit vectors from the head to the camera, from ``(yaw_deg, pitch_deg)`` rows (the roll is left out)."""
    yaw, pitch = np.radians(np.asarray(angles, dtype=np.float64).reshape(-1, 2)).T
    return np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], axis=1)


def pick_views(angles, sharpness, taken, settings: QCSettings = SETTINGS) -> list[int]:
    """The candidates to use, as indices into ``angles``, in the order they were picked.

    ``angles`` are the candidates' ``(yaw_deg, pitch_deg)`` in the convention of
    ``landmarks.pose.camera_angles`` (pitch positive from above), ``sharpness`` their blur scores, and
    ``taken`` the angles of the views that are used anyway (the slot photos).
    """
    count = len(angles)
    if count <= settings.max_extra_views:
        return list(range(count))
    sharpness = np.asarray(sharpness, dtype=np.float64)
    where = _directions(angles)
    apart = np.degrees(np.arccos(np.clip(where @ where.T, -1.0, 1.0)))  # candidate to candidate
    covered = _directions(taken)
    gap = np.degrees(np.arccos(np.clip(where @ covered.T, -1.0, 1.0))).min(axis=1, initial=np.inf)
    free = np.ones(count, dtype=bool)
    picked: list[int] = []

    def take(index: int) -> None:
        picked.append(index)
        free[index] = False
        np.minimum(gap, apart[index], out=gap)

    below = np.flatnonzero(np.asarray(angles, dtype=np.float64)[:, 1] <= -settings.below_pitch_deg)
    if below.size:
        take(int(below[sharpness[below].argmax()]))
    while len(picked) < settings.max_extra_views:
        farthest = int(np.where(free, gap, -np.inf).argmax())
        # A neighbour may stand in for it when it is sharper and not itself beside a view already taken.
        close = free & (apart[farthest] < settings.close_view_deg) & (gap >= settings.close_view_deg)
        close[farthest] = True
        take(int(np.where(close, sharpness, -np.inf).argmax()))
    return picked
