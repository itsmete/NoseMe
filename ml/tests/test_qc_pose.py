"""Head angles from MediaPipe's transform. Expected values come from the sign rules, not from the code."""

import numpy as np
import pytest
from test_qc_fakes import pose_matrix

from noseme_ml.landmarks.pose import camera_angles, head_angles

FRONT = np.diag([1.0, -1.0, -1.0])  # a camera in front of the face: head frame to x right, y down, z forward


def test_fitted_camera_angles_have_the_signs_of_the_interface_document():
    c, s = np.cos(np.radians(45)), np.sin(np.radians(45))
    on_the_right = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])  # the camera stands at (-s, 0, c)
    assert camera_angles(on_the_right) == pytest.approx((-45, 0, 0), abs=1e-6)  # right side to the camera
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    above = np.array([[1, 0, 0], [0, -c, s], [0, -s, -c]])  # the camera stands at (0, s, c), looking down
    assert camera_angles(above) == pytest.approx((0, 20, 0), abs=1e-6)
    c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
    turned = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ FRONT  # the head's +Y lands on (-s, -c): top left
    assert (turned @ [0, 1, 0])[:2] == pytest.approx((-s, -c))
    assert camera_angles(turned) == pytest.approx((0, 0, 15), abs=1e-6)
    assert camera_angles(FRONT) == pytest.approx((0, 0, 0), abs=1e-9)


def test_facing_the_camera_is_zero_on_all_axes():
    assert head_angles(np.eye(4)) == pytest.approx((0, 0, 0), abs=1e-9)


def test_nose_pointing_to_the_right_of_the_photo_is_negative_yaw_like_right45():
    # Camera space: x to the right of the photo. A nose along (sin 45, 0, cos 45) shows the right cheek.
    matrix = np.eye(4)
    s = np.sin(np.radians(45))
    matrix[:3, :3] = [[s, 0, s], [0, 1, 0], [-s, 0, s]]  # takes the nose axis (0, 0, 1) to (s, 0, s)
    yaw, pitch, roll = head_angles(matrix)
    assert (yaw, pitch, roll) == pytest.approx((-45, 0, 0), abs=1e-6)


def test_nose_pointing_to_the_left_of_the_photo_is_positive_yaw_like_left45():
    yaw, _, _ = head_angles(pose_matrix(yaw_deg=45))
    forward = pose_matrix(yaw_deg=45)[:3, 2]
    assert forward[0] < 0  # the nose points to the left of the photo
    assert yaw == pytest.approx(45, abs=1e-6)


def test_nose_pointing_up_is_positive_pitch():
    matrix = np.eye(4)
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    matrix[:3, :3] = [[1, 0, 0], [0, c, s], [0, -s, c]]  # takes (0, 0, 1) to (0, s, c): nose up
    assert head_angles(matrix) == pytest.approx((0, 20, 0), abs=1e-6)


def test_head_tilted_counterclockwise_in_the_photo_is_positive_roll():
    matrix = np.eye(4)
    c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
    matrix[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]  # takes up (0, 1, 0) to (-s, c, 0): top to the left
    assert head_angles(matrix) == pytest.approx((0, 0, 15), abs=1e-6)


def test_scale_and_translation_in_the_matrix_do_not_change_the_angles():
    matrix = pose_matrix(-30, 10, 5)
    matrix[:3, :3] *= 7.5
    matrix[:3, 3] = (1, -2, -46)
    assert head_angles(matrix) == pytest.approx((-30, 10, 5), abs=1e-6)


def test_the_turn_between_two_heads_is_the_angle_that_separates_them():
    from noseme_ml.landmarks.pose import turn_between

    assert turn_between(pose_matrix(10), pose_matrix(10)) == pytest.approx(0, abs=1e-5)
    assert turn_between(pose_matrix(-20), pose_matrix(15)) == pytest.approx(35)
    assert turn_between(pose_matrix(0, 12), 3 * pose_matrix(0, -8)) == pytest.approx(20)  # scale is ignored
