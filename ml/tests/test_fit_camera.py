"""Camera maths and landmark weights of the fit, against numbers worked out by hand."""

import math

import numpy as np
import pytest
import torch

from noseme_ml.fit.camera import focal_px, look_at, project, skew, so3_exp
from noseme_ml.fit.weights import FACE_OVAL, geman_mcclure_weight, static_weights, visibility


def test_focal_of_a_26_mm_phone_on_a_4032_by_3024_photo_is_about_3028_pixels():
    diagonal = math.hypot(4032, 3024)  # 5040
    assert focal_px(26.0, 4032, 3024) == pytest.approx(26.0 / 43.27 * 5040)
    assert focal_px(26.0, 4032, 3024) == pytest.approx(3028.4, abs=0.1)
    assert diagonal == pytest.approx(5040)


def test_missing_exif_focal_falls_back_to_26_mm():
    assert focal_px(None, 1000, 1000) == focal_px(26.0, 1000, 1000)


def test_quarter_turn_about_z_sends_x_to_y():
    rot = so3_exp(torch.tensor([0.0, 0.0, math.pi / 2], dtype=torch.float64))
    torch.testing.assert_close(
        rot @ torch.tensor([1.0, 0, 0], dtype=torch.float64), torch.tensor([0.0, 1, 0], dtype=torch.float64)
    )


def test_rotation_is_exactly_the_identity_at_zero_and_has_the_cross_product_derivative():
    w = torch.zeros(3, dtype=torch.float64)
    assert torch.equal(so3_exp(w), torch.eye(3, dtype=torch.float64))
    jac = torch.func.jacfwd(so3_exp)(w)  # (3, 3, 3): d R / d w_k
    for k in range(3):
        unit = torch.zeros(3, dtype=torch.float64)
        unit[k] = 1.0
        torch.testing.assert_close(jac[..., k], skew(unit))


def test_a_batch_of_axis_angles_gives_proper_rotations():
    rot = so3_exp(torch.randn(5, 3, dtype=torch.float64))
    torch.testing.assert_close(rot @ rot.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand(5, 3, 3))
    torch.testing.assert_close(torch.linalg.det(rot), torch.ones(5, dtype=torch.float64))


def test_front_camera_turns_the_head_by_a_half_turn_about_x():
    rot, trans = look_at(0.0, 500.0, torch.float64)
    torch.testing.assert_close(rot, torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)))
    torch.testing.assert_close(
        trans, torch.tensor([0.0, 0.0, 500.0], dtype=torch.float64)
    )  # head 500 mm ahead


def test_positive_azimuth_puts_the_camera_on_the_persons_left_and_sees_the_face_from_the_side():
    rot, trans = look_at(90.0, 400.0, torch.float64)
    camera_in_head = -rot.T @ trans
    torch.testing.assert_close(
        camera_in_head, torch.tensor([400.0, 0.0, 0.0], dtype=torch.float64)
    )  # +X is the left
    nose = rot @ torch.tensor([0.0, 0.0, 100.0], dtype=torch.float64) + trans  # the face points along +Z
    assert nose[0] == pytest.approx(-100.0)  # a left profile shows the nose on the left of the image
    assert nose[2] == pytest.approx(400.0)  # and neither nearer nor farther than the head center


def test_project_puts_the_axis_on_the_principal_point_and_scales_by_focal_over_depth():
    pts = torch.tensor([[0.0, 0.0, 500.0], [50.0, -25.0, 500.0]])
    px = project(pts, 1000.0, torch.tensor([300.0, 400.0]))
    torch.testing.assert_close(px, torch.tensor([[300.0, 400.0], [400.0, 350.0]]))  # 50 mm at 500 mm: 100 px


def test_visibility_is_one_facing_the_camera_zero_edge_on_and_smooth_between():
    points = torch.tensor([[0.0, 0.0, 400.0]] * 4)
    # normals at 0, 60 (cos 0.5), 75 (cos 0.2588) and 90 degrees to the camera ray (-z)
    angles = torch.tensor([0.0, 60.0, 75.0, 90.0]).deg2rad()
    normals = torch.stack([torch.sin(angles), torch.zeros(4), -torch.cos(angles)], -1)
    got = visibility(points, normals, 0.1, 0.5)
    t = (0.2588190451 - 0.1) / 0.4
    assert got[0] == pytest.approx(1.0)
    assert got[1] == pytest.approx(1.0)
    assert got[2] == pytest.approx(t * t * (3 - 2 * t), abs=1e-6)
    assert got[3] == pytest.approx(0.0)


def test_a_surface_facing_away_has_zero_visibility():
    assert visibility(torch.tensor([[0.0, 0.0, 400.0]]), torch.tensor([[0.0, 0.0, 1.0]]))[0] == 0.0


def test_only_the_face_outline_is_down_weighted():
    ids = np.array([4, 10, 152, 300])
    assert static_weights(ids, 0.3).tolist() == [1.0, 0.3, 0.3, 1.0]
    assert len(FACE_OVAL) == 36 and len(set(FACE_OVAL)) == 36


def test_robust_weight_is_one_at_zero_a_quarter_at_the_scale_and_small_far_out():
    r = torch.tensor([0.0, 3.0, 30.0])
    w = geman_mcclure_weight(r, 3.0)
    assert w[0] == 1.0
    assert w[1] == pytest.approx(0.25)  # 1 / (1 + 1)^2
    assert w[2] < 0.01
