"""Posing a photo of the head in profile without landmarks, on the painted ball of test_texture_views (CPU, no
assets), and the pipeline's hook: a 90 degree slot photo without a face waits to be posed by its outline."""

import numpy as np
import pytest
from test_texture_views import DISTANCE, FOCAL, ball, camera, photo

from noseme_ml.texture.profile_views import pose_from_side, side_directions
from noseme_ml.texture.views import Trusted


@pytest.fixture(scope="module")
def scene():
    vertices, faces, colors = ball()
    views = [camera(0, -10), camera(-45, -5), camera(45, -5)]
    photos = [photo(vertices, faces, colors, view)[0] for view in views]
    return vertices, faces, colors, Trusted(vertices, faces, photos, views)


def turned_by(rotation, other) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation @ other.T) - 1) / 2, -1, 1))))


def test_the_directions_tried_stand_to_the_side_asked_for():
    right = np.array(side_directions((-1.0,)))  # a slot: around 90 degrees
    assert (right[:, 0] <= -70).all() and (right[:, 0] >= -110).all() and (right[:, 0] == -90).any()
    both = np.array(side_directions())  # an extra: either side, a little wider
    assert (both[:, 0] > 0).sum() == (both[:, 0] < 0).sum() and np.abs(both[:, 0]).min() == 60


def test_the_cameras_are_judged_many_at_once_as_one_at_a_time(scene):
    from noseme_ml.texture.profile_views import _Judge, rotations_of
    from noseme_ml.texture.views import _View, coarse, rotation_of

    vertices, faces, colors, trusted = scene
    view = camera(-80, 5)
    image, _ = photo(vertices, faces, colors, view)
    picture, scale = coarse(image, FOCAL / DISTANCE)
    poses = np.array([[-80.0, 5.0, 0.0, *view.translation], [-70.0, 0.0, 5.0, *(view.translation + 5.0)]])
    assert np.allclose(rotations_of(poses[:, :3])[1], rotation_of(-70.0, 0.0, 5.0))
    center = view.center_px
    batch = _Judge(trusted, np.arange(len(vertices)), picture, scale, FOCAL, center)(poses)
    for pose, value in zip(poses, batch, strict=True):
        one = trusted.agreement(picture, scale, _View(rotation_of(*pose[:3]), pose[3:], FOCAL, center))
        assert one is not None and abs(value - one) < 1e-3, (value, one)


def test_a_profile_photo_is_posed_by_its_outline_and_what_the_45_degree_photos_show(scene):
    vertices, faces, colors, trusted = scene
    view = camera(-84, 6, 4, shift=(10.0, -8.0))  # the person's right side, a little from above
    image, classes = photo(vertices, faces, colors, view)
    found = pose_from_side(trusted, np.zeros(len(vertices), bool), image, classes, FOCAL, (-1.0,))
    assert found is not None
    rotation, translation, agreement = found
    turn = turned_by(rotation, view.rotation)
    assert turn < 6 and np.abs(translation - view.translation).max() < 0.05 * DISTANCE, (turn, translation)
    assert agreement > 0.6


def test_an_extra_in_profile_is_found_on_whichever_side_it_shows(scene):
    vertices, faces, colors, trusted = scene
    view = camera(78, -4)
    image, classes = photo(vertices, faces, colors, view)
    found = pose_from_side(trusted, np.zeros(len(vertices), bool), image, classes, FOCAL)
    assert found is not None and turned_by(found[0], view.rotation) < 6


def test_a_search_seeded_by_the_profile_camera_finds_the_pose_near_that_camera(scene):
    from noseme_ml.texture.profile_views import SEED_MM
    from noseme_ml.texture.views import rotation_of

    vertices, faces, colors, trusted = scene
    view = camera(-84, 6, 4, shift=(10.0, -8.0))
    image, classes = photo(vertices, faces, colors, view)
    seed = rotation_of(-90.0, 0.0, 0.0), view.translation + [8.0, -6.0, 0.0]  # at 90 degrees, a little off
    found = pose_from_side(trusted, np.zeros(len(vertices), bool), image, classes, FOCAL, (-1.0,), seed)
    assert found is not None
    rotation, translation, _ = found
    assert turned_by(rotation, view.rotation) < 6
    assert np.abs(translation - view.translation).max() < 0.05 * DISTANCE
    assert np.abs(translation - seed[1])[:2].max() <= SEED_MM + 1e-6


def test_a_profile_photo_of_something_else_gets_no_pose(scene):
    vertices, faces, _, trusted = scene
    other = np.random.default_rng(1).random((len(vertices), 3))  # the same ball painted otherwise
    image, classes = photo(vertices, faces, other, camera(-90, 0))
    assert pose_from_side(trusted, np.zeros(len(vertices), bool), image, classes, FOCAL) is None
