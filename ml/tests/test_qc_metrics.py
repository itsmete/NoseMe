"""Measurements on invented gray images with an invented face outline (see test_qc_fakes)."""

import numpy as np
import pytest
from test_qc_fakes import face, textured

from noseme_ml.qc.metrics import measure, neutral_score

W, H = 400, 600


def metrics(image, **kwargs):
    return measure(image, face(image.shape[1], image.shape[0], **kwargs))


def test_neutral_score_is_one_minus_the_strongest_of_smile_jaw_and_pucker():
    assert neutral_score({}) == 1.0
    assert neutral_score({"jawOpen": 0.3}) == pytest.approx(0.7)
    assert neutral_score({"mouthSmileLeft": 0.8, "mouthSmileRight": 0.4, "jawOpen": 0.1}) == pytest.approx(
        0.4
    )
    assert neutral_score({"mouthPucker": 0.25, "jawOpen": 0.1}) == pytest.approx(0.75)
    assert neutral_score({"jawOpen": 1.4}) == 0.0


def test_face_fraction_and_pixels_come_from_the_landmark_box():
    m = metrics(textured(W, H), size=0.45)
    assert m.face_px == pytest.approx(0.45 * H, abs=1)
    assert m.face_fraction == pytest.approx(0.45, abs=0.005)


def test_sharp_texture_scores_far_higher_than_a_flat_image():
    assert metrics(textured(W, H, contrast=60)).blur_score > 300
    assert metrics(textured(W, H, contrast=0)).blur_score == pytest.approx(0, abs=1e-9)


def test_blur_score_does_not_depend_on_the_resolution_of_the_same_face():
    small = metrics(textured(W, H, contrast=40, seed=1)).blur_score
    large = metrics(np.kron(textured(W, H, contrast=40, seed=1), np.ones((3, 3, 1), np.uint8))).blur_score
    assert large / small == pytest.approx(1, rel=0.5)


def test_brightness_is_the_mean_luma_on_the_face_and_clipping_is_counted():
    assert metrics(textured(W, H, mean=100, contrast=0)).brightness == pytest.approx(100 / 255, abs=0.01)
    assert metrics(textured(W, H, mean=100, contrast=0)).clipped_fraction == 0
    assert metrics(textured(W, H, mean=255, contrast=0)).clipped_fraction == 1


def test_dark_face_has_a_low_bright_end():
    assert metrics(textured(W, H, mean=40, contrast=10)).p90_brightness < 0.25


def test_light_from_one_side_shows_as_cheek_imbalance():
    image = textured(W, H, mean=140, contrast=0)
    even = metrics(image).light_imbalance
    image[:, W // 2 :] = 70  # right half of the photo is in shadow: the person's left cheek
    assert even == pytest.approx(0, abs=1e-6)
    assert metrics(image).light_imbalance == pytest.approx(2 * 70 / 210, rel=0.05)


def test_pose_and_expression_are_taken_from_the_detection():
    m = metrics(textured(W, H), yaw=-43, blendshapes={"jawOpen": 0.5})
    assert m.yaw_deg == pytest.approx(-43, abs=1e-6)
    assert m.neutral_score == pytest.approx(0.5)
