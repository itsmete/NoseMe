"""The finished result: the frame and the scale only change coordinates, the pictures stay the same."""

import numpy as np
import pytest
import torch

from noseme_ml.fit.camera import project
from noseme_ml.fit.multiview import fit_views
from noseme_ml.fit.result import finish
from noseme_ml.fit.synthetic import render_scene, toy_anchors, toy_head


@pytest.fixture(scope="module")
def finished():
    model, ids, eyeballs = toy_head(n_landmarks=468)
    scene = render_scene(model, eyeballs, np.random.default_rng(4), n_shape=6, noise_px=1.0, size=1.08)
    raw = fit_views(scene.views, model, ids)
    anchors = toy_anchors(model, ids)
    return model, ids, scene, raw, finish(raw, scene.views, model, ids, eyeballs, anchors)


def test_cameras_in_the_head_frame_draw_the_same_picture_as_the_fit(finished):
    model, ids, scene, raw, result = finished
    in_frame = model.layer(torch.as_tensor(result.vertices_mm, dtype=torch.float32)[None])[0].double()
    in_fit = model.points(raw.shape, raw.expression)
    for i, cam in enumerate(result.cameras):
        centre = torch.tensor(cam.center_px, dtype=torch.float64)
        got = project(
            in_frame @ torch.as_tensor(cam.rotation).T + torch.as_tensor(cam.translation),
            cam.focal_px,
            centre,
        )
        was = project(
            in_fit @ torch.as_tensor(raw.rotation[i]).T + torch.as_tensor(raw.translation[i]),
            raw.focal_px[i],
            centre,
        )
        # a new origin, a turned frame and a bigger head, with the cameras moved to match: same pixels
        assert (got - was).norm(dim=-1).max() < 0.01  # float32 vertices, hundredths of a pixel


def test_the_head_is_scaled_toward_the_iris_but_not_all_the_way(finished):
    _, _, _, _, result = finished
    assert result.iris.n_eyes >= 2
    assert 1.0 < result.scale < result.iris.factor  # truth is 1.08: the iris says more than the average does
    assert result.scale == pytest.approx(result.iris.factor**0.5, rel=0.03)


def test_the_result_carries_cameras_errors_and_timings(finished):
    _, _, scene, _, result = finished
    assert len(result.cameras) == len(scene.views) == 5
    assert result.rmse_px.shape == (5,)
    assert {"init", "optimize", "total", "finish"} <= result.timings.keys()
    assert result.vertices_mm.shape == (642, 3)
