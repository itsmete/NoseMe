"""Starting poses from PnP on the mean head, at every azimuth the capture uses."""

import numpy as np
import pytest
import torch

from noseme_ml.fit.camera import focal_px, look_at, project
from noseme_ml.fit.init import azimuth_of, candidate_azimuths, initial_pose
from noseme_ml.fit.synthetic import toy_head

SIZE = (1000, 1333)
F = focal_px(26.0, *SIZE)
CENTER = torch.tensor([SIZE[0] / 2, SIZE[1] / 2], dtype=torch.float64)


@pytest.fixture(scope="module")
def mean_head():
    model, ids, _ = toy_head(n_landmarks=468)
    zero_s, zero_e = torch.zeros(6, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    return model.points(zero_s, zero_e).numpy(), model.normals(zero_s, zero_e).numpy()


def photo(points, azimuth, distance=420.0, shift_px=(12.0, -9.0)):
    rot, trans = look_at(azimuth, distance, torch.float64)
    px = project(torch.as_tensor(points) @ rot.T + trans, F, CENTER).numpy()
    return px + np.array(shift_px)  # the head is not exactly centered in the photo


@pytest.mark.parametrize("azimuth", [0.0, 45.0, -45.0, 90.0, -90.0, 20.0])
def test_the_azimuth_of_a_photo_is_found_without_being_told(mean_head, azimuth):
    points, normals = mean_head
    guess = initial_pose(points, normals, photo(points, azimuth), np.ones(len(points)), F, 500.0, 666.5)
    assert guess is not None
    assert azimuth_of(guess.rotation, guess.translation) == pytest.approx(azimuth, abs=2.0)
    assert guess.score < 0.02  # median miss under 2 percent of the face size


def test_the_distance_is_found_within_a_few_percent(mean_head):
    points, normals = mean_head
    guess = initial_pose(
        points, normals, photo(points, 45.0, distance=420.0), np.ones(len(points)), F, 500.0, 666.5
    )
    camera_distance = np.linalg.norm(-guess.rotation.T @ guess.translation)
    assert camera_distance == pytest.approx(420.0, rel=0.03)


def test_a_hint_narrows_the_search_to_a_few_degrees_around_it():
    assert candidate_azimuths(-45.0) == [-65.0, -55.0, -45.0, -35.0, -25.0]
    assert len(candidate_azimuths(None)) == 15
    assert candidate_azimuths(None)[0] == -105.0 and candidate_azimuths(None)[-1] == 105.0


def test_scrambled_landmarks_score_far_worse_than_real_ones(mean_head):
    points, normals = mean_head
    rng = np.random.default_rng(0)
    real = photo(points, 0.0)
    junk = real[rng.permutation(len(real))]
    good = initial_pose(points, normals, real, np.ones(len(points)), F, 500.0, 666.5)
    bad = initial_pose(points, normals, junk, np.ones(len(points)), F, 500.0, 666.5)
    assert bad is None or bad.score > 10 * good.score
