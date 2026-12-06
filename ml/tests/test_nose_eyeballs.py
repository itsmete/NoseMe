"""The eyeball offsets on the eyelid toy: a plate in front of two balls, and a photo with its irises."""

import numpy as np
from test_nose_eyelids import EYE_X, RADIUS, toy
from test_nose_refine import FRONT

from noseme_ml.nose import eyeballs
from noseme_ml.nose.eyeballs import IRIS_CENTERS, MAX_MM, eyeball_offsets
from noseme_ml.nose.profile import project


def facing_pixels(vertices, balls):
    """Where the point of each eyeball that faces the camera lands in the photo."""
    eye = -FRONT.rotation.T @ FRONT.translation
    out = []
    for ball in balls:
        center = vertices[ball].mean(0)
        toward = (eye - center) / np.linalg.norm(eye - center)
        out.append(project(FRONT, (center + RADIUS * toward)[None])[0][0])
    return np.array(out)


def photo(vertices, balls, moves_mm):
    """Landmarks whose iris centers lie ``moves_mm`` (x, y of each eye, the left first) off the eyeballs."""
    pixels = np.zeros((478, 2))
    eye = -FRONT.rotation.T @ FRONT.translation
    for number, ball, move in zip(IRIS_CENTERS[::-1], balls, moves_mm, strict=True):  # 473 is the left eye
        center = vertices[ball].mean(0) + (*move, 0.0)
        toward = (eye - center) / np.linalg.norm(eye - center)
        pixels[number] = project(FRONT, (center + RADIUS * toward)[None])[0][0]
    return pixels


def test_each_eyeball_goes_to_its_iris_alone_and_the_skin_stays():
    vertices, faces, mask, balls, _ = toy()
    pixels = photo(vertices, balls, [(1.7, 0.4), (-1.2, -0.6)])
    offsets = eyeball_offsets(vertices, faces, mask, balls, FRONT, pixels)
    moved = vertices + offsets
    assert np.abs(facing_pixels(moved, balls) - pixels[list(IRIS_CENTERS[::-1])]).max() < 0.2  # px
    for ball, move in zip(balls, [(1.7, 0.4), (-1.2, -0.6)], strict=True):
        assert np.ptp(offsets[ball], axis=0).max() < 1e-9  # as a whole
        assert np.allclose(offsets[ball][0, :2], move, atol=0.1)  # mm
    plate = np.flatnonzero(~np.isin(np.arange(len(vertices)), np.concatenate(balls)))
    assert not offsets[plate].any()  # the socket, the lids and the skin around them stay where they are


def test_the_old_way_takes_the_socket_along(monkeypatch):
    monkeypatch.setattr(eyeballs, "CARRY_SOCKET", True)
    vertices, faces, mask, balls, _ = toy()
    pixels = photo(vertices, balls, [(1.7, 0.4), (-1.2, -0.6)])
    offsets = eyeball_offsets(vertices, faces, mask, balls, FRONT, pixels)
    moved = vertices + offsets
    assert np.abs(facing_pixels(moved, balls) - pixels[list(IRIS_CENTERS[::-1])]).max() < 0.2  # px
    for ball, move in zip(balls, [(1.7, 0.4), (-1.2, -0.6)], strict=True):
        assert np.ptp(offsets[ball], axis=0).max() < 1e-9  # as a whole
        assert np.allclose(offsets[ball][0, :2], move, atol=0.1)  # mm
    plate = np.flatnonzero(~np.isin(np.arange(len(vertices)), np.concatenate(balls)))
    over_left = plate[np.linalg.norm(vertices[plate, :2] - (EYE_X, 0.0), axis=1) < 6]
    assert np.allclose(offsets[over_left], offsets[balls[0]][0], atol=1e-9)  # the socket goes along
    between = plate[np.abs(vertices[plate, 0]) < 15]  # the plate between the two eye regions
    assert np.abs(offsets[between]).max() < 0.75 * 1.7  # there the move fades out
    assert not offsets[between[np.abs(vertices[between, 0]) < 10]].any()  # to nothing, two rings on


def test_an_eyeball_moves_no_farther_than_the_cap_and_not_without_irises():
    vertices, faces, mask, balls, _ = toy()
    pixels = photo(vertices, balls, [(5.0, 0.0), (0.0, 0.0)])
    offsets = eyeball_offsets(vertices, faces, mask, balls, FRONT, pixels)
    assert np.isclose(np.linalg.norm(offsets[balls[0]][0]), MAX_MM)
    assert np.abs(offsets[balls[1]]).max() < 0.02
    assert not eyeball_offsets(vertices, faces, mask, balls, FRONT, pixels[:468]).any()
