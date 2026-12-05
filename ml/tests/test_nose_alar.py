"""The alar crease on a toy: a plate with a crease marked on it, and a photo with a dark line next to it."""

from dataclasses import replace

import numpy as np
import pytest
from test_nose_eyelids import PLATE_Z, toy
from test_nose_refine import FRONT

from noseme_ml.nose import alar

CAMERA = replace(FRONT, focal_px=6000.0, center_px=(600.0, 600.0))
PX = 6000.0 / (400.0 - PLATE_Z)  # pixels per mm on the plate, 15.6
SIZE = 1200
MOVE = np.array([1.0, -1.0])  # mm: the photo's line stands this far off the mesh's crease, 1.26 mm across it


def at(x: float, y: float) -> int:
    """The plate vertex at (x, y) mm: the toy's grid has 2 mm steps from (-52, -20)."""
    return int((y + 20) / 2) * 53 + int((x + 52) / 2)


# The person's left crease runs down the wing's side and in toward the sill; the wing lies inside it.
LEFT = ((at(22, 6), at(20, 0), at(14, -2)), at(16, 6))
RIGHT = ((at(-22, 6), at(-20, 0), at(-14, -2)), at(-16, 6))


def distance_to_line(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """mm from ``points`` (N, 2) to the polyline through ``corners``, each stretch run on a little."""
    best = np.full(len(points), np.inf)
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        along = (b - a) / np.linalg.norm(b - a)
        off = points - a
        on = (off @ along).clip(-2.0, np.linalg.norm(b - a) + 2.0)
        best = np.minimum(best, np.linalg.norm(off - on[:, None] * along, axis=1))
    return best


def line_of(vertices: np.ndarray, crease) -> np.ndarray:
    """The photo's line for a crease: ``MOVE`` off it, away from the wing on either side of the face."""
    return vertices[list(crease), :2] + MOVE * (np.sign(vertices[crease[1], 0]), 1.0)


def photo(vertices: np.ndarray, sides) -> np.ndarray:
    """Light skin with a dark line next to each crease, as the camera sees the plate."""
    grey = np.full((SIZE, SIZE), 200.0)
    v, u = np.mgrid[:SIZE, :SIZE]
    mm = np.stack([(u.ravel() - 600) / PX, -(v.ravel() - 600) / PX], 1)  # plate x, y of each pixel
    for crease, _ in sides:
        near = np.linalg.norm(mm - vertices[crease[1], :2], axis=1) < 14
        gap = distance_to_line(mm[near], line_of(vertices, crease))
        grey.ravel()[near] -= 70 * np.exp(-(gap**2) / (2 * 0.35**2))
    return np.repeat(grey.astype(np.uint8)[:, :, None], 3, 2)


@pytest.fixture
def scene(monkeypatch):
    vertices, faces, _, _, _ = toy()
    monkeypatch.setattr(alar, "SIDES", (LEFT, RIGHT))
    return vertices, faces


def test_the_dark_line_next_to_the_crease_is_found(scene):
    vertices, _ = scene
    pixels, clear = alar.crease_shift(photo(vertices, (LEFT,)), CAMERA, vertices, 0)
    assert clear
    found = np.stack([(pixels[:, 0] - 600) / PX, -(pixels[:, 1] - 600) / PX], 1)
    assert distance_to_line(found, line_of(vertices, LEFT[0])).max() < 0.2  # mm
    assert np.linalg.norm(found - vertices[list(LEFT[0]), :2], axis=1) == pytest.approx(1.26, abs=0.25)
    plain = np.full((SIZE, SIZE, 3), 200, np.uint8)
    assert not alar.crease_shift(plain, CAMERA, vertices, 0)[1]  # no line: this photo is left out


def test_the_crease_goes_to_the_line_and_the_plate_around_it_follows(scene):
    vertices, faces = scene
    offsets = alar.alar_base_offsets(vertices, faces, [(CAMERA, photo(vertices, (LEFT, RIGHT)))])
    moved = vertices + offsets
    for crease, _ in (LEFT, RIGHT):
        assert distance_to_line(moved[list(crease), :2], line_of(vertices, crease)).max() < 0.4  # mm
    assert np.abs(offsets[:, 2]).max() < 0.15  # one photo: next to nothing along its line of sight
    assert not offsets[np.linalg.norm(vertices[:, :2] - (0.0, 14.0), axis=1) < 6].any()  # the plate far off
    assert np.abs(offsets[at(20, -4)]).max() > 0.3  # a neighbour under the crease follows


def test_without_a_clear_line_nothing_moves(scene):
    vertices, faces = scene
    plain = np.full((SIZE, SIZE, 3), 200, np.uint8)
    assert not alar.alar_base_offsets(vertices, faces, [(CAMERA, plain)]).any()
    assert not alar.alar_base_offsets(vertices, faces, []).any()
    away = replace(CAMERA, azimuth_deg=40.0)  # turned to the person's left: it shows the left crease only
    offsets = alar.alar_base_offsets(vertices, faces, [(away, photo(vertices, (LEFT, RIGHT)))])
    assert np.abs(offsets[list(LEFT[0])]).max() > 0.5 and np.abs(offsets[list(RIGHT[0])]).max() < 0.05
