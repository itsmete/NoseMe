"""The face's outline in a profile photo, brow to chin, as a line of pixels.

MediaPipe's landmarks give up on a head turned 90 degrees, but its segmenter does not: the edge between
face skin and background is the person's own profile. The segmenter works at 256 px, so it runs once more on
a crop around the face, and every outline point then moves to the strongest image edge next to it.
"""

from __future__ import annotations

import cv2
import numpy as np

from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN

CROP_MARGIN = 0.4  # of the face's size, around the face skin of the first pass
SNAP_PX = 5  # how far (crop pixels, each way) an outline point may move to reach the image edge
MIN_POINTS = 40  # fewer outline points than this is no profile


def _longest_run(keep: np.ndarray) -> np.ndarray:
    """Indices of the longest run of True in a closed loop."""
    if keep.all() or not keep.any():
        return np.flatnonzero(keep)
    start = int(np.flatnonzero(~keep)[0])
    rolled = np.roll(keep, -start)  # now the loop starts outside a run
    edges = np.flatnonzero(np.diff(np.r_[0, rolled.astype(np.int8), 0]))
    begin, end = edges[::2], edges[1::2]
    best = int(np.argmax(end - begin))
    return (np.arange(begin[best], end[best]) + start) % len(keep)


def _snap(points: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Move each point of the line along its normal to the strongest brightness edge within ``SNAP_PX``."""
    smooth = cv2.GaussianBlur(points.astype(np.float32)[None], (1, 15), 0)[0]  # the line without stair steps
    tangent = np.gradient(smooth, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    edge = np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1))
    steps = np.arange(-SNAP_PX, SNAP_PX + 0.5, 0.5, dtype=np.float32)
    at = smooth[:, None] + steps[None, :, None] * normal[:, None]  # (N, S, 2)
    strength = cv2.remap(edge, at[..., 0], at[..., 1], cv2.INTER_LINEAR)
    strength *= 1 - 0.5 * np.abs(steps) / SNAP_PX  # between two edges, the nearer one
    best = steps[np.argmax(strength, axis=1)]
    best = cv2.medianBlur(best[None].astype(np.float32), 5)[0]  # one stray edge does not dent the line
    return cv2.GaussianBlur((smooth + best[:, None] * normal)[None], (1, 7), 0)[0]


def face_profile(rgb: np.ndarray, segmenter) -> np.ndarray | None:
    """``(N, 2)`` pixels (x, y) along the face's outline in a profile photo, or None if there is none."""
    height, width = rgb.shape[:2]
    ys, xs = np.nonzero(segmenter.classes(rgb) == FACE_SKIN)
    if len(xs) < 100:
        return None
    pad = int(CROP_MARGIN * max(np.ptp(xs), np.ptp(ys)))
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    crop = rgb[y0 : min(height, ys.max() + pad), x0 : min(width, xs.max() + pad)]
    classes = segmenter.classes(crop)
    person, skin = classes != BACKGROUND, (classes == FACE_SKIN).astype(np.uint8)
    loops, _ = cv2.findContours(person.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not loops or not skin.any():
        return None
    loop = max(loops, key=len)[:, 0]  # (N, 2) x, y around the person
    # The face's side of the loop: at face skin, and in front of the middle of that skin.
    skin_y, skin_x = np.nonzero(skin)
    middle = skin_x.mean()
    facing = np.sign(middle - np.nonzero(person[np.unique(skin_y)])[1].mean()) or 1.0
    near_skin = cv2.dilate(skin, np.ones((5, 5), np.uint8))[loop[:, 1], loop[:, 0]] > 0
    inside = (loop.min(1) > 1) & (loop[:, 0] < crop.shape[1] - 2) & (loop[:, 1] < crop.shape[0] - 2)
    run = _longest_run(near_skin & inside & ((loop[:, 0] - middle) * facing > 0))
    if len(run) < MIN_POINTS:
        return None
    line = _snap(loop[run], cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))[::2]
    line = line if line[0, 1] < line[-1, 1] else line[::-1]  # top to bottom
    return line.astype(np.float64) + (x0, y0)
