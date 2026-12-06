"""The nostrils on a toy: two plates facing down, each with a tube 10 mm up into it, closed at its end."""

import numpy as np

from noseme_ml.nose import nostrils

PROFILE = [(9.0, 0.0), (7.0, 0.0), (5.5, 0.0), (4.0, 0.0)]  # (radius, height) mm: the plate, out to in
PROFILE += [(4.0, h) for h in (1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.0)] + [
    (2.0, 10.0)
]  # the wall, the end's ring
TURNS = 24


def tube(x0: float) -> tuple[np.ndarray, np.ndarray]:
    """A plate around x0 facing down (-y) and its tube up into +y, closed by a fan at its end."""
    angle = np.arange(TURNS) * 2 * np.pi / TURNS
    rings = [np.c_[x0 + r * np.cos(angle), np.full(TURNS, h), r * np.sin(angle)] for r, h in PROFILE]
    vertices = np.concatenate([*rings, [[x0, 10.0, 0.0]]])
    faces = []
    for i in range(len(PROFILE) - 1):
        for j in range(TURNS):
            a, b = i * TURNS + j, i * TURNS + (j + 1) % TURNS
            faces += [[a, b, a + TURNS], [b, b + TURNS, a + TURNS]]
    last, end = (len(PROFILE) - 1) * TURNS, len(vertices) - 1
    faces += [[last + j, last + (j + 1) % TURNS, end] for j in range(TURNS)]
    return vertices, np.array(faces)


def toy() -> tuple[np.ndarray, np.ndarray]:
    (left, faces), (right, more) = tube(-12.0), tube(12.0)
    return np.r_[left, right], np.r_[faces, more + len(left)]


def facing(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def test_the_toy_faces_out_of_its_solid():
    vertices, faces = toy()
    plate = (vertices[faces].mean(1)[:, 1] < 0.01) & (
        np.linalg.norm(vertices[faces].mean(1)[:, [2]], axis=1) < 9
    )
    assert (facing(vertices, faces)[plate, 1] < -0.99).all()  # the plates face down, into the air


def test_the_tubes_and_their_ends_are_inside_and_the_plates_are_not():
    vertices, faces = toy()
    inside = nostrils.nostril_insides(vertices, faces, np.ones(len(vertices), bool))
    wall = (np.abs(np.hypot(vertices[:, 0] - np.sign(vertices[:, 0]) * 12, vertices[:, 2]) - 4) < 0.01) & (
        vertices[:, 1] > 2
    )
    end = vertices[:, 1] > 9.9
    plate = np.hypot(np.abs(vertices[:, 0]) - 12, vertices[:, 2]) > 6
    assert (inside[wall] > 0.5).all() and (inside[end] > 0.5).all()
    assert (inside[plate] == 0).all()


def test_each_tube_becomes_a_shallow_dish_under_its_unmoved_rim_and_nothing_folds():
    vertices, faces = toy()
    inside = nostrils.nostril_insides(vertices, faces, np.ones(len(vertices), bool))
    moved = vertices + nostrils.nostril_offsets(vertices, faces, inside)
    assert np.allclose(moved[inside <= 0.5], vertices[inside <= 0.5])  # the plates and the rims stay
    rim = vertices[inside > 0.5, 1].min()  # the lowest ring that moves: the dish hangs from it
    assert moved[:, 1].max() <= rim + nostrils.DEPTH_MM + 0.5  # was 10 mm deep
    assert moved[inside > 0.5, 1].max() > rim + 0.5 * nostrils.DEPTH_MM  # a dish, not a lid
    assert ((facing(vertices, faces) * facing(moved, faces)).sum(1) > -0.5).all()  # no triangle turned over
    dish = (inside[faces] > 0.5).all(1) & (vertices[faces].mean(1)[:, 1] > 9.9)
    assert (facing(moved, faces)[dish, 1] < -0.5).all()  # the end now faces out of the opening
