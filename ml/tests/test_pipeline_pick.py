"""Which extras and video frames a job uses: the pick over invented angles. No photos."""

import dataclasses

from noseme_ml.pipeline.pick import pick_views
from noseme_ml.qc.settings import SETTINGS

SLOTS = [(0.0, 0.0), (-45.0, 0.0), (45.0, 0.0)]


def few(count: int):
    return dataclasses.replace(SETTINGS, max_extra_views=count)


def test_twelve_or_fewer_views_are_all_used():
    assert pick_views([(10.0 * i, 0.0) for i in range(12)], [1.0] * 12, SLOTS) == list(range(12))


def test_thirty_views_give_twelve_spread_over_yaw_and_pitch():
    grid = [(yaw, pitch) for pitch in (-20.0, 0.0, 20.0) for yaw in range(-90, 91, 20)]  # 3 rows of 10
    picked = pick_views(grid, [50.0] * 30, SLOTS)
    assert len(picked) == len(set(picked)) == 12
    yaws, pitches = zip(*(grid[i] for i in picked), strict=True)
    assert min(yaws) == -90 and max(yaws) == 90  # both profiles
    assert {-20.0, 20.0} <= set(pitches)  # from above and from below, not one row of yaws
    assert pitches.count(0.0) <= 4  # the slots already show the level row


def test_a_sharper_neighbour_does_not_pull_the_views_together():
    yaws = [-75.0 + 5.0 * i for i in range(29)]  # one row, each view sharper than the one before
    picked = pick_views([(yaw, 0.0) for yaw in yaws], [50.0 + i for i in range(29)], SLOTS, few(6))
    used = sorted([yaws[i] for i in picked] + [yaw for yaw, _ in SLOTS])
    assert len(picked) == 6 and used[0] <= -70 and used[-1] == 65
    assert min(b - a for a, b in zip(used, used[1:], strict=False)) >= 10


def test_a_view_from_below_is_used_even_when_others_are_farther_from_the_slots():
    views = [(90.0, 0.0), (-90.0, 0.0), (5.0, -30.0), (4.0, -26.0), (0.0, 30.0)]
    sharpness = [90.0, 90.0, 20.0, 30.0, 90.0]
    assert pick_views(views, sharpness, SLOTS, few(1)) == [3]  # the sharper of the two from below
    assert pick_views(views[:2] + views[4:], [90.0] * 3, SLOTS, few(1)) != [2]  # from above is no such view


def test_sharpness_decides_between_close_views_and_the_angle_between_far_ones():
    views = [(20.0, 0.0), (23.0, 0.0), (90.0, 0.0), (-90.0, 0.0), (22.0, 30.0)]
    sharpness = [90.0, 40.0, 10.0, 12.0, 15.0]
    picked = pick_views(views, sharpness, SLOTS, few(4))
    # The blurry profiles and the view from above show something new: they come before the sharp view that
    # sits beside a slot. Of the two views 3 degrees apart only the sharper is used.
    assert sorted(picked) == [0, 2, 3, 4]
    assert pick_views(views, [40.0, 90.0, 10.0, 12.0, 15.0], SLOTS, few(4))[-1] == 1
