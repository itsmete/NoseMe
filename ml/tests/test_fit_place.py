"""Cameras for views that had no part in the fit, on a toy head (no faces)."""

from dataclasses import replace

import numpy as np

from noseme_ml.fit import Fitter, ViewObservation
from noseme_ml.fit.synthetic import render_scene, toy_anchors, toy_head


def scene_and_fitter():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(11), n_shape=6, noise_px=1.0)
    return scene, Fitter(model, ids, eyeballs, toy_anchors(model, ids))


def test_a_view_left_out_of_the_fit_is_posed_on_the_head_where_the_joint_fit_puts_it():
    scene, fitter = scene_and_fitter()  # front, right45, left45, right90, left90
    fit = fitter.fit(scene.views[:3])
    hinted = [
        replace(view, azimuth_deg=hint) for view, hint in zip(scene.views[3:], (-80.0, 80.0), strict=True)
    ]

    placed = fitter.place(fit, hinted)

    joint = fitter.fit(scene.views).cameras[3:]
    for camera, reference in zip(placed, joint, strict=True):
        assert camera.rmse_px < 2.5  # noise of 1 px per axis gives 1.4
        turn = np.arccos((np.trace(camera.rotation @ reference.rotation.T) - 1) / 2)
        assert np.degrees(turn) < 2.0  # the two fits' head frames differ a little too
        assert camera.image_size == reference.image_size
        assert abs(camera.focal_px / reference.focal_px - 1) < 0.05
    assert placed[0].azimuth_deg < -70 and placed[1].azimuth_deg > 70
    assert len(fit.cameras) == 3  # the fit itself is not changed


def test_a_view_that_is_no_face_gets_no_camera():
    scene, fitter = scene_and_fitter()
    fit = fitter.fit(scene.views[:3])
    flat = np.zeros((478, 3), dtype=np.float32)
    flat[:, 0] = np.arange(478)  # every landmark on one line
    assert fitter.place(fit, [ViewObservation(flat, scene.views[0].image_size, 26.0)]) == [None]
