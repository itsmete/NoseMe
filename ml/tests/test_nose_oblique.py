"""The nose's outline in a turned photo, on a drawn head: a disc with a nose sticking out to the right."""

from dataclasses import dataclass

import cv2
import numpy as np

from noseme_ml.nose import oblique
from noseme_ml.nose.profile import line_distance


@dataclass(frozen=True)
class Camera:
    rotation: np.ndarray
    translation: np.ndarray
    focal_px: float = 1000.0
    center_px: tuple = (500.0, 500.0)
    azimuth_deg: float = 50.0


CAMERA = Camera(np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 500.0]))  # 2 px per mm at z = 0


def head() -> np.ndarray:
    """FLAME-sized vertices around the origin, the nasion 20 mm above and the tip 20 mm below and 35 mm to
    the right of it (in the photo: +x right, +y down)."""
    vertices = np.zeros((5023, 3))
    vertices[:, :2] = np.random.default_rng(0).normal(0, 30, (5023, 2))
    vertices[oblique.NASION] = (20.0, 20.0, 0.0)
    vertices[oblique.TIP] = (55.0, -20.0, 0.0)
    return vertices


def drawn() -> np.ndarray:
    """The head as the photo shows it: a disc, and the nose a triangle from the nasion out to the tip."""
    mask = np.zeros((1000, 1000), np.uint8)
    cv2.circle(mask, (500, 500), 80, 1, -1)
    cv2.fillPoly(mask, [np.array([[540, 400], [610, 540], [500, 560]], np.int32)], 1)
    return mask > 0


def test_the_nose_points_where_its_tip_is():
    assert oblique.pointing(CAMERA, head()) == 1.0
    mirrored = head() * (-1.0, 1.0, 1.0)
    assert oblique.pointing(CAMERA, mirrored) == -1.0


def test_the_outline_beside_the_nose_runs_from_above_the_nasion_around_the_tip_to_the_subnasale():
    mask = drawn()
    cv2.circle(mask.view(np.uint8), (552, 576), 12, 1, -1)  # an upper lip under the nose
    line = oblique.nose_side(mask, CAMERA, head())
    assert line is not None
    assert line[0, 1] < line[-1, 1]  # top to bottom
    assert (line[:, 0] > 500).all()  # on the nose's side of the head
    assert line[:, 1].min() >= 460 - 12 - 1  # from 6 mm (12 px) over the nasion (y 460)
    tip = int(np.argmin(np.abs(line[:, 0] - 610)))
    assert np.abs(line[tip, 0] - 610) < 2  # it passes the tip
    # Under the tip it runs back to the deepest point before the lip, and stops there.
    assert line[-1, 1] > 550 and line[-1, 0] == line[tip:, 0].min()
    assert line[-1, 1] < 568 and line[:, 0].max() == 610  # it stops before the lip, the band reaches to 568


def test_an_outline_along_hair_is_left_out():
    line = np.stack([np.full(60, 100.0), np.arange(60.0)], 1)
    classes = np.full((80, 200), oblique.FACE_SKIN, np.uint8)
    classes[:25] = oblique.HAIR  # hair over the top of the line
    kept = oblique.off_hair(line, classes)
    assert kept is not None and kept[0, 1] >= 24 and kept[-1, 1] == 59


def test_an_outline_s_outward_side_can_be_given_and_then_decides_the_sign():
    line = np.stack([np.full(20, 100.0), np.arange(20.0)], 1)  # a straight vertical line at x = 100
    right = np.array([[105.0, 10.0]])
    assert line_distance(right, line, np.array([1.0, 0.0]))[0][0] == 5.0
    assert line_distance(right, line, np.array([-1.0, 0.0]))[0][0] == -5.0


def test_an_offset_is_agreed_where_each_photo_alone_asks_for_enough_of_it():
    joint = np.array([[0.0, 0.0, 4.0]] * 3)
    alone = np.array(
        [
            [[-2.0, 0.0, 2.0], [-2.0, 0.0, 2.0], [-0.5, 0.0, 0.5]],  # the left photo alone
            [[2.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.5]],  # the right photo alone
        ]
    )
    # Both ask for half of it; only the left one does; together they reach far more than either asks.
    assert np.allclose(oblique.agreement(joint, alone), [1.0, 0.0, 0.0])


def test_an_offset_over_the_cap_is_kept_only_where_both_turned_photos_ask_for_it(monkeypatch):
    forward = np.zeros((5, 3))
    forward[:, 2] = 4.0
    asked = {"left": forward * (-0.5, 0.0, 0.5), "right": forward * (0.5, 0.0, 0.5)}

    def solved(vertices, faces, nose, rows, lines, config):
        return forward if len(lines) > 1 else asked[lines[0]]

    monkeypatch.setattr(oblique, "region_offsets", solved)
    monkeypatch.setattr(oblique, "dorsum_rows", lambda vertices, nose: np.arange(5))
    vertices, nose = np.zeros((5, 3)), np.ones(5, bool)
    assert np.allclose(oblique.oblique_offsets(vertices, None, nose, ["left", "right"]), forward)  # 4 mm
    asked["right"] = np.zeros((5, 3))
    one_asks = oblique.oblique_offsets(vertices, None, nose, ["left", "right"])
    assert np.allclose(np.linalg.norm(one_asks, axis=1), oblique.CAP_MM)
    assert np.allclose(oblique.oblique_offsets(vertices, None, nose, ["left"]), forward / 2)  # one photo


def test_an_outline_s_bulge_is_measured_over_its_own_chord_from_the_nasion_to_its_tip():
    y = np.linspace(440.0, 560.0, 121)  # from over the nasion (y 460) past the tip (y 540)
    x = 540 + 70 * np.clip((y - 460) / 80, 0, 1) + 8 * np.sin(np.pi * np.clip((y - 460) / 80, 0, 1))
    x[y > 540] -= 2 * (y[y > 540] - 540)  # under the tip the outline runs back
    shape = oblique.chord_shape(np.stack([x, y], 1), CAMERA, head(), 460.0)
    assert shape is not None
    bulge = shape[0]
    assert abs(bulge[0]) < 0.5 and abs(bulge[-1]) < 0.5  # nothing at the chord's ends
    assert 2.7 < bulge[len(bulge) // 2] < 3.3  # 8 px out in x: 6 px along the chord's normal, at 2 px/mm


def test_without_a_turned_photo_the_shape_step_moves_nothing():
    vertices = head()
    assert not oblique.oblique_shape_offsets(vertices, np.zeros((0, 3), int), np.ones(5023, bool), []).any()
