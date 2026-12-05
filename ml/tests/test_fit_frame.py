"""The contract head frame, with the axes worked out by hand."""

import numpy as np
import pytest

from noseme_ml.fit.frame import ORBITALE_DROP_MM, Anchors, head_frame


def test_frame_axes_for_a_hand_made_head():
    verts = np.zeros((4, 3))
    verts[0] = [70.0, -3.0, -34.0]  # left tragion, +X
    verts[1] = [-70.0, -3.0, -34.0]  # right tragion
    lid_left, lid_right = np.array([31.0, 17.0, 34.0]), np.array([-31.0, 17.0, 34.0])

    rot, origin = head_frame(verts, lid_left, lid_right, Anchors(tragion_left=0, tragion_right=1))

    np.testing.assert_allclose(origin, [0.0, -3.0, -34.0])  # the tragion midpoint
    np.testing.assert_allclose(rot[0], [1.0, 0.0, 0.0])  # X: right tragion to left tragion
    # Lid midpoint (0, 17, 34), origin (0, -3, -34): a first "up" of (0, 0.95937, -0.28217).
    # Orbitale is the lid 8 mm along minus that: (0, 9.3251, 36.2573).
    # From the origin that is (0, 12.3251, 70.2573), 71.3302 long.
    np.testing.assert_allclose(rot[2], [0.0, 0.172789, 0.984959], atol=1e-6)
    np.testing.assert_allclose(rot[1], [0.0, 0.984959, -0.172789], atol=1e-6)  # up, 90 degrees from forward
    assert ORBITALE_DROP_MM == 8.0
    assert np.linalg.det(rot) == pytest.approx(1.0)


def test_both_tragions_lie_in_the_frankfurt_plane_and_the_eye_rim_is_close_to_it():
    rng = np.random.default_rng(0)
    verts = rng.normal(size=(6, 3)) * 20
    verts[0], verts[1] = [75.0, 0.0, -30.0], [-69.0, 4.0, -36.0]  # an uneven pair of ears
    lids = np.array([[30.0, 15.0, 36.0], [-33.0, 18.0, 31.0]])

    rot, origin = head_frame(verts, lids[0], lids[1], Anchors(0, 1))

    assert ((verts[0] - origin) @ rot.T)[1] == pytest.approx(0.0, abs=1e-9)
    assert ((verts[1] - origin) @ rot.T)[1] == pytest.approx(0.0, abs=1e-9)
    lid_height = ((lids.mean(0) - origin) @ rot.T)[1]
    assert lid_height == pytest.approx(ORBITALE_DROP_MM, abs=0.5)  # the lid margin is 8 mm above the rim


def test_the_frame_moves_with_the_head_so_a_turned_head_gets_the_same_coordinates():
    rng = np.random.default_rng(1)
    verts = rng.normal(size=(6, 3)) * 20
    verts[0], verts[1] = [75.0, 0.0, -30.0], [-69.0, 4.0, -36.0]
    lids = np.array([[30.0, 15.0, 36.0], [-33.0, 18.0, 31.0]])
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)  # a proper rotation

    rot, origin = head_frame(verts, lids[0], lids[1], Anchors(0, 1))
    moved_verts = verts @ turn.T + 5.0
    rot2, origin2 = head_frame(moved_verts, lids[0] @ turn.T + 5.0, lids[1] @ turn.T + 5.0, Anchors(0, 1))

    np.testing.assert_allclose((moved_verts - origin2) @ rot2.T, (verts - origin) @ rot.T, atol=1e-9)
