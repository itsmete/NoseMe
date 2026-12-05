"""The renderer of the image-level synthetic heads (#74)."""

import cv2
import numpy as np
import torch

from noseme_ml.fit.camera import focal_px, look_at
from noseme_ml.fit.synthetic import toy_head
from noseme_ml.learn.render import draw


def test_the_renderer_fills_the_head_silhouette_and_leaves_grey_background_around_it():
    model, _, _ = toy_head(n_landmarks=468)
    verts = model.vertices(torch.zeros(6, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)).numpy()
    rot, trans = (a.numpy() for a in look_at(20.0, 400.0, torch.float64))
    red = np.tile([1.0, 0.0, 0.0], (len(verts), 1))
    image = draw(verts, model.flame.faces, red, rot, trans, np.random.default_rng(0), size=(200, 260))
    cam = verts @ rot.T + trans
    pixels = (cam[:, :2] / cam[:, 2:] * focal_px(26.0, 200, 260) + [100, 130]).astype(np.float32)
    head = (image[..., 0] > 0) & (image[..., 1] == 0)
    assert abs(head.sum() / cv2.contourArea(cv2.convexHull(pixels)) - 1) < 0.02  # the ellipsoid is convex
    assert len(set(image[0, 0])) == 1  # a corner: grey background
