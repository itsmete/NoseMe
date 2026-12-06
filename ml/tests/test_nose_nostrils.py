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


class Camera:
    """A camera under the toy looking up at it (+y), image x along +x."""

    def __init__(self, focal_px: float = 3000.0, distance: float = 150.0):
        self.rotation = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # head +y is the camera's forward
        self.translation = np.array([0.0, 0.0, distance])
        self.focal_px, self.center_px = focal_px, (600.0, 600.0)


def below_photo(vertices: np.ndarray, inside: np.ndarray, camera, apart_mm: float, shift_mm: float):
    """Skin with each nostril's hole drawn dark, ``apart_mm`` further from the middle each, and both moved
    ``shift_mm`` along +x."""
    import cv2

    photo = np.full((1200, 1200, 3), 190, np.uint8)
    for sign in (1.0, -1.0):
        disk = vertices[(inside > 0.5) & (sign * vertices[:, 0] > 0)]
        disk = disk + [sign * apart_mm + shift_mm, 0, 0]
        pixels, _ = nostrils.project(camera, disk)
        hull = cv2.convexHull(np.round(pixels).astype(np.int32))
        cv2.fillConvexPoly(photo, hull, (25, 15, 12))
    return photo


def test_a_photo_from_below_moves_the_nostrils_to_its_own_but_not_by_its_camera_s_shift():
    vertices, faces = toy()
    nose = np.ones(len(vertices), bool)
    inside = nostrils.nostril_insides(vertices, faces, nose)
    camera = Camera()
    rim = (inside > 0.5) & (np.abs(vertices[:, 1]) < 2.0)

    def moved(apart: float, shift: float) -> np.ndarray:
        photo = below_photo(vertices, inside, camera, apart, shift)
        offsets = nostrils.nostril_shape_offsets(vertices, faces, nose, inside, [(camera, photo)])
        return np.sign(vertices[rim, 0]) * offsets[rim, 0]  # mm away from the middle

    assert 0.6 < np.median(moved(1.0, 0.0)) < 1.4  # the photo's nostrils are 1 mm further apart each
    assert abs(np.median(moved(0.0, 1.5))) < 0.3  # both 1.5 mm to one side: the camera, not the nose
