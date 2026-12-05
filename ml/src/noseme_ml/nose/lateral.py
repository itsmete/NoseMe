"""Where the front photo puts the nose from side to side: its midline and its width, by MediaPipe.

MediaPipe's nose points are not on the surface points the embedding gives them: across the nose each pair
of them reads a width that is a fixed share of the true one. ``PAIRS`` holds that share, measured on 40
rendered FLAME heads with a known shape (the renderer of #257, the true mesh through the true camera). A
pair's width in the photo is divided by it, about the pair's own middle, so the middle (a nose that leans
to one side) is kept as the photo has it. On real photos MediaPipe follows a nose moved sideways in the
picture by about three quarters, so what it shows of a leaning nose is a careful under-reading.

Only the pixel x of these points is used, in the front photo: there it is the head's side-to-side axis.
Depth and height stay with the fit and the profile lines.
"""

from __future__ import annotations

import numpy as np

MIDLINE = (168, 6, 197, 195, 5, 4, 1, 19, 94, 2)  # root to subnasale
# (person's right, person's left): MediaPipe's width over the true width. Standard deviation 0.04 to 0.09.
PAIRS: dict[tuple[int, int], float] = {
    (64, 294): 1.034, (48, 278): 1.019, (129, 358): 0.957, (98, 327): 0.928, (102, 331): 1.073,
    (49, 279): 1.045, (198, 420): 0.980, (131, 360): 1.001, (115, 344): 0.985, (220, 440): 0.962,
    (45, 275): 0.993, (79, 309): 0.980, (166, 392): 0.870, (59, 289): 0.884, (219, 439): 0.951,
    (218, 438): 0.927, (237, 457): 0.985, (44, 274): 1.009, (60, 290): 0.956, (75, 305): 0.913,
    (240, 460): 0.951, (235, 455): 0.966,
}  # fmt: skip


def lateral_targets(
    landmarks_px: np.ndarray, numbers: np.ndarray, pairs: dict[tuple[int, int], float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels ``(N, 2)`` for the embedded landmarks ``numbers`` (MediaPipe's own), and which to use, 0 or 1.

    ``landmarks_px`` are the front photo's (MediaPipe's numbering). The x of a pair's two points is moved to
    its calibrated width. The second array is 1 for the x of a midline or pair point and 0 everywhere else.
    """
    pairs = PAIRS if pairs is None else pairs
    target = np.asarray(landmarks_px, dtype=np.float64)[:, :2].copy()
    for (right, left), share in pairs.items():
        middle = (target[right, 0] + target[left, 0]) / 2
        target[[right, left], 0] = middle + (target[[right, left], 0] - middle) / share
    used = np.isin(numbers, MIDLINE + tuple(n for pair in pairs for n in pair))
    return target[numbers], np.stack([used, np.zeros(len(numbers), bool)], 1).astype(np.float64)
