"""Which photos the nose stage takes as profiles."""

from types import SimpleNamespace

import numpy as np

from noseme_ml.nose import contour, stage


def test_a_view_fitted_at_72_degrees_is_a_profile_candidate_and_one_at_50_is_not(monkeypatch):
    tried = []
    monkeypatch.setattr(contour, "face_profile", lambda rgb, segmenter: tried.append(int(rgb[0, 0, 0])))
    views = ["front", "right90", "left45"]
    fit = SimpleNamespace(cameras=[SimpleNamespace(azimuth_deg=a) for a in (0.0, -72.0, 50.0)])
    images = {view: np.full((4, 4, 3), i, np.uint8) for i, view in enumerate(views)}
    images["extra"] = np.full((4, 4, 3), 9, np.uint8)  # a photo without a face: no fitted angle
    list(stage.profile_lines(np.zeros((5023, 3)), np.arange(10), fit, views, images, segmenter=object()))
    assert tried == [1, 9]  # right90 and the faceless photo; not the front, not the view at 50 degrees
