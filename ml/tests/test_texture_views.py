"""Whether a photo shows the head where its camera says, and posing a photo from below without landmarks:
on a bumpy ball with a painted pattern, drawn into photos by its own points (CPU, no assets)."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from noseme_ml.landmarks.pose import camera_angles
from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN
from noseme_ml.texture.views import Trusted, pose_from_below, rotation_of

SIDE, FOCAL, DISTANCE = 240, 480.0, 400.0  # the 160 mm ball is 190 px wide


def ball():
    """A ball of 80 mm, flatter front to back so that its outline tells its direction, with dark and
    red patches: (vertices, faces, (V, 3) colors in 0..1)."""
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=80.0)
    vertices = np.asarray(mesh.vertices) * [1.0, 1.2, 0.8]
    rng = np.random.default_rng(0)
    colors = np.full((len(vertices), 3), 0.7)
    for center in rng.normal(size=(40, 3)):
        near = np.linalg.norm(mesh.vertices / 80.0 - center / np.linalg.norm(center), axis=1) < 0.35
        colors[near] = rng.random(3) * [0.9, 0.5, 0.5]
    return vertices, np.asarray(mesh.faces), colors


def camera(yaw: float, pitch: float, roll: float = 0.0, shift=(0.0, 0.0)):
    translation = np.array([shift[0], shift[1], DISTANCE])
    return SimpleNamespace(
        rotation=rotation_of(yaw, pitch, roll),
        translation=translation,
        focal_px=FOCAL,
        center_px=(SIDE / 2, SIDE / 2),
    )


def photo(vertices, faces, colors, view):
    """The ball as ``view`` sees it: (SIDE, SIDE, 3) uint8 on a white wall, and the segmenter's classes."""
    import cv2

    cam = vertices @ view.rotation.T + view.translation
    pixels = cam[:, :2] / cam[:, 2:] * FOCAL + SIDE / 2
    image = np.full((SIDE, SIDE, 3), 255, np.uint8)
    classes = np.full((SIDE, SIDE), BACKGROUND, np.uint8)
    depth = cam[faces][:, :, 2].mean(1)
    for face in faces[np.argsort(-depth)]:  # far triangles first: the near ones cover them
        corners = np.round(pixels[face]).astype(np.int32)
        cv2.fillConvexPoly(image, corners, (colors[face].mean(0) * 255).tolist())
        cv2.fillConvexPoly(classes, corners, int(FACE_SKIN))
    return image, classes


@pytest.fixture(scope="module")
def scene():
    vertices, faces, colors = ball()
    views = [camera(0, -10), camera(-45, -5), camera(45, -5)]
    photos = [photo(vertices, faces, colors, view)[0] for view in views]
    return vertices, faces, colors, Trusted(vertices, faces, photos, views)


def test_rotation_of_is_the_inverse_of_camera_angles():
    for angles in [(0, 0, 0), (10, -60, 5), (-20, -35, -15), (30, 20, 10)]:
        np.testing.assert_allclose(camera_angles(rotation_of(*angles)), angles, atol=1e-6)


def test_a_photo_agrees_with_the_others_through_its_own_camera_and_not_through_a_wrong_one(scene):
    vertices, faces, colors, trusted = scene
    view = camera(20, -30)
    image, _ = photo(vertices, faces, colors, view)
    assert trusted.fits(image, view)
    assert not trusted.fits(image, camera(-40, 10, 30))  # the head turned elsewhere
    assert not trusted.fits(image, camera(20, -30, shift=(60.0, 40.0)))  # the head put beside itself


def test_a_photo_from_below_is_posed_by_its_outline_and_what_the_others_show(scene):
    vertices, faces, colors, trusted = scene
    view = camera(8, -60, -6, shift=(15.0, -10.0))
    image, classes = photo(vertices, faces, colors, view)
    below = np.zeros(len(vertices), bool)
    found = pose_from_below(trusted, below, image, classes, FOCAL)
    assert found is not None
    rotation, translation, agreement = found
    turn = np.degrees(np.arccos(np.clip((np.trace(rotation @ view.rotation.T) - 1) / 2, -1, 1)))
    assert turn < 6 and np.abs(translation - view.translation).max() < 0.05 * DISTANCE, (turn, translation)
    assert agreement > 0.6


def test_a_photo_of_something_else_gets_no_pose(scene):
    vertices, faces, _, trusted = scene
    rng = np.random.default_rng(1)
    other = rng.random((len(vertices), 3))  # the same ball painted otherwise
    image, classes = photo(vertices, faces, other, camera(0, -60))
    assert pose_from_below(trusted, np.zeros(len(vertices), bool), image, classes, FOCAL) is None
