"""Starting poses from PnP on the mean head, at every azimuth the capture uses."""

import numpy as np
import pytest
import torch

from noseme_ml.fit import init
from noseme_ml.fit.camera import focal_px, look_at, project
from noseme_ml.fit.init import PoseGuess, azimuth_of, candidate_azimuths, initial_pose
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


@pytest.mark.parametrize(
    ("true", "hint"), [(-45.0, 45.0), (45.0, -45.0), (-90.0, 90.0), (50.0, 45.0), (-38.0, -45.0)]
)
def test_a_wrong_hint_is_not_trusted_a_swapped_slot_and_a_few_degrees_off_are_both_found(
    mean_head, true, hint
):
    points, normals = mean_head
    guess = initial_pose(points, normals, photo(points, true), np.ones(len(points)), F, 500.0, 666.5, hint)
    assert guess is not None
    assert azimuth_of(guess.rotation, guess.translation) == pytest.approx(true, abs=2.0)


def fake_search(true: float, tried: list[float]):
    """Stands in for one PnP try: good only within 10 degrees of the true azimuth, bad elsewhere."""

    def try_azimuth(azimuth, *_):
        tried.append(azimuth)
        return PoseGuess(np.eye(3), np.zeros(3), azimuth, 0.001 if abs(azimuth - true) <= 10 else 0.4)

    return try_azimuth


def test_a_hint_that_scores_badly_makes_the_search_cover_the_whole_half_circle(monkeypatch):
    tried: list[float] = []
    monkeypatch.setattr(init, "_try_azimuth", fake_search(true=-45.0, tried=tried))
    guess = initial_pose(
        np.zeros((9, 3)), np.zeros((9, 3)), np.ones((9, 2)), np.ones(9), F, 500.0, 666.5, 45.0
    )
    assert guess is not None and guess.azimuth_deg == -45.0
    assert set(candidate_azimuths(45.0)) <= set(tried) and -45.0 in tried  # hinted window first, then all


def test_a_hint_that_scores_well_is_not_second_guessed(monkeypatch):
    tried: list[float] = []
    monkeypatch.setattr(init, "_try_azimuth", fake_search(true=45.0, tried=tried))
    initial_pose(np.zeros((9, 3)), np.zeros((9, 3)), np.ones((9, 2)), np.ones(9), F, 500.0, 666.5, 45.0)
    assert sorted(tried) == sorted(candidate_azimuths(45.0))


def test_the_measured_yaw_comes_first_then_the_slot_angle_then_everything(monkeypatch):
    tried: list[float] = []
    monkeypatch.setattr(init, "_try_azimuth", fake_search(true=-45.0, tried=tried))
    args = (np.zeros((9, 3)), np.zeros((9, 3)), np.ones((9, 2)), np.ones(9), F, 500.0, 666.5)

    guess = initial_pose(
        *args, azimuth_hint=60.0, fallback_hint=-40.0
    )  # measured 60 is wrong, the slot is near

    assert guess is not None and guess.azimuth_deg in (-50.0, -40.0)  # both are within 10 degrees of -45
    assert tried[:5] == candidate_azimuths(60.0) and tried[5:10] == candidate_azimuths(-40.0)
    assert len(tried) == 10  # the slot window scored well, so the half circle was never searched
