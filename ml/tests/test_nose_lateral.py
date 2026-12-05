"""The front photo's side-to-side nose targets: invented landmark positions, expected values by hand."""

import numpy as np

from noseme_ml.nose.lateral import MIDLINE, PAIRS, lateral_targets


def landmarks() -> np.ndarray:
    points = np.zeros((478, 3))
    points[:, 0], points[:, 1] = 500.0, np.arange(478)
    points[64, 0], points[294, 0] = 440.0, 580.0  # a pair whose middle is at 510: the nose leans by 10 px
    points[4, 0] = 512.0
    return points


def test_a_pair_is_set_to_its_calibrated_width_about_its_own_middle():
    numbers = np.array([64, 294, 4, 10])
    pixels, each = lateral_targets(landmarks(), numbers, {(64, 294): 1.25})
    assert pixels[:, 0].tolist() == [510 - 70 / 1.25, 510 + 70 / 1.25, 512.0, 500.0]  # 454 and 566
    assert pixels[:, 1].tolist() == [64.0, 294.0, 4.0, 10.0]  # y is not touched
    assert each.tolist() == [[1, 0], [1, 0], [1, 0], [0, 0]]  # x of the pair and the midline point only


def test_the_measured_shares_cover_both_wings_and_stay_near_one():
    assert all(0.85 < share < 1.1 for share in PAIRS.values())
    assert (64, 294) in PAIRS and (129, 358) in PAIRS and 4 in MIDLINE
    numbers = np.arange(478)
    pixels, each = lateral_targets(landmarks(), numbers)
    assert each[:, 1].sum() == 0 and each[:, 0].sum() == len(MIDLINE) + 2 * len(PAIRS)
    assert pixels[64, 0] == 510 - 70 / PAIRS[(64, 294)]
