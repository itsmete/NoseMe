"""The nose offsets on a toy ridge (no faces): a strip of surface with a crest, seen from side and front."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from noseme_ml.nose.profile import line_distance, midline, profile_camera, project, side_rotation
from noseme_ml.nose.refine import OffsetConfig, region_of, region_offsets

NX, NY, STEP = 21, 41, 2.0


@dataclass(frozen=True)
class Camera:
    rotation: np.ndarray
    translation: np.ndarray
    focal_px: float = 1000.0
    center_px: tuple = (500.0, 500.0)
    azimuth_deg: float = 0.0
    rmse_px: float = 0.0


def ridge(bump: float = 0.0, wide: float = 0.0):
    """A crest along Y (the "dorsum") on a plate. ``bump`` raises a hump on the crest, ``wide`` pushes the
    flanks apart. Returns vertices (mm), faces, the region mask and the crest's vertex numbers."""
    x, y = np.meshgrid((np.arange(NX) - NX // 2) * STEP, (np.arange(NY) - NY // 2) * STEP)
    x, y = x.ravel(), y.ravel()
    z = 20 * np.exp(-(x**2) / 60) + bump * np.exp(-(x**2 + (y - 6) ** 2) / 40)
    flank = wide * np.sign(x) * np.exp(-((np.abs(x) - 8) ** 2 + y**2) / 30)
    quad = np.array(
        [[j * NX + i, j * NX + i + 1, (j + 1) * NX + i] for j in range(NY - 1) for i in range(NX - 1)]
    )
    faces = np.concatenate([quad, np.stack([quad[:, 1], quad[:, 1] + NX, quad[:, 2]], 1)])
    mask = (np.abs(x) < 13) & (np.abs(y) < 24)
    return np.stack([x + flank, y, z], 1), faces, mask, np.flatnonzero(x == 0)


SIDE = Camera(side_rotation(90.0), np.array([0.0, 0.0, 400.0]), azimuth_deg=90.0)
FRONT = Camera(np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 400.0]))


def test_the_region_fades_from_its_border_inward_and_never_reaches_outside():
    _, faces, mask, _ = ridge()
    region, fade = region_of(mask, faces, OffsetConfig(grow_rings=3, fade_rings=3))
    assert mask[region].sum() == mask.sum() and len(region) > mask.sum()  # grown by three rings
    assert 0 < fade.min() < 0.3 and fade.max() == 1.0
    assert (fade[mask[region]] == 1.0).all()  # the fade stays in the grown band


def test_a_fade_wider_than_the_grown_band_is_refused():
    with pytest.raises(ValueError):
        OffsetConfig(grow_rings=1, fade_rings=3)


def test_midline_is_the_template_vertices_on_the_symmetry_plane():
    template = ridge()[0]
    assert set(midline(template)) == set(np.flatnonzero(template[:, 0] == 0))


def test_a_profile_line_moves_the_crest_onto_it_smoothly_and_only_inside_the_region():
    flat, faces, mask, crest = ridge()
    truth = ridge(bump=3.0)[0]
    line = project(SIDE, truth[crest])[0]
    offsets = region_offsets(flat, faces, mask, crest, [(SIDE, line)])
    inner = crest[np.abs(flat[crest, 1]) < 16]

    def gap(vertices):
        distance, _, ok = line_distance(project(SIDE, vertices[inner])[0], line)
        return np.abs(distance[ok]).mean() * 0.4  # mm: 400 mm away with a focal length of 1000 px

    assert gap(flat) > 0.5 and gap(flat + offsets) < 0.2 * gap(flat)
    region, _ = region_of(mask, faces, OffsetConfig())
    assert not offsets[np.setdiff1d(np.arange(len(flat)), region)].any()
    # The crest's neighbors follow it: no step between a moved vertex and the next one.
    steps = np.linalg.norm(offsets[faces[:, 0]] - offsets[faces[:, 1]], axis=1)
    assert steps.max() < 0.5 * np.linalg.norm(offsets, axis=1).max()


def test_smoothing_mostly_across_lets_the_crest_s_profile_bend_and_keeps_the_ridge_whole():
    flat, faces, mask, crest = ridge()
    line = project(SIDE, ridge(bump=3.0)[0][crest])[0]
    inner = crest[np.abs(flat[crest, 1]) < 16]
    top = crest[np.argmin(np.abs(flat[crest, 1] - 6))]  # the hump's top
    beside = np.flatnonzero((flat[:, 1] == flat[top, 1]) & (np.abs(flat[:, 0]) == 2 * STEP))

    def solved(along):
        offsets = region_offsets(
            flat, faces, mask, crest, [(SIDE, line)], config=OffsetConfig(smooth=30.0, along=along)
        )
        distance, _, ok = line_distance(project(SIDE, (flat + offsets)[inner])[0], line)
        return np.abs(distance[ok]).mean(), offsets[beside, 2] / offsets[top, 2]

    (stiff, stiff_beside), (bent, bent_beside) = solved(1.0), solved(0.1)
    assert bent < 0.7 * stiff  # the crest follows the hump closer
    assert (bent_beside > 0.7).all() and (stiff_beside > 0.7).all()  # and its flanks still go with it


def test_landmarks_widen_the_flanks_and_leave_the_crest_to_the_profile():
    flat, faces, mask, crest = ridge()
    truth = ridge(wide=2.0)[0]
    corners = faces[mask[faces].all(1)][::3]  # a landmark in the middle of every third triangle
    weights = np.full((len(corners), 3), 1 / 3)
    views = []
    for azimuth in (0.0, 40.0, -40.0):
        camera = Camera(side_rotation(azimuth), np.array([0.0, 0.0, 400.0]), azimuth_deg=azimuth)
        views.append((camera, project(camera, truth[corners].mean(1))[0]))
    offsets = region_offsets(flat, faces, mask, crest, [], (corners, weights, views))
    left, right = (
        np.flatnonzero((flat[:, 0] == 8) & (flat[:, 1] == 0)),
        np.flatnonzero((flat[:, 0] == -8) & (flat[:, 1] == 0)),
    )
    widened = (offsets[left, 0] - offsets[right, 0]).item()
    assert 2.0 < widened < 4.5  # the truth is 4 mm wider there
    assert np.abs(offsets[crest]).max() < 0.5  # no landmark is trusted on the midline


def test_a_view_can_count_only_the_x_pixel_of_some_landmarks():
    flat, faces, mask, crest = ridge()
    truth = ridge(wide=2.0)[0]
    corners = faces[mask[faces].all(1)][::3]
    weights = np.full((len(corners), 3), 1 / 3)
    pixels = project(FRONT, truth[corners].mean(1))[0]
    pixels[:, 1] += 10.0  # 4 mm off in y: must not count
    left_side = flat[corners].mean(1)[:, 0] > 0
    each = np.stack([left_side, np.zeros(len(corners), bool)], 1).astype(float)  # x of the left flank only
    config = OffsetConfig(lateral_mm=None)
    offsets = region_offsets(
        flat, faces, mask, crest, [], (corners, weights, [(FRONT, pixels, each)]), config
    )
    left, right = (np.flatnonzero((flat[:, 0] == side) & (flat[:, 1] == 0)) for side in (8, -8))
    assert 1.0 < offsets[left, 0].item() < 2.3  # the truth is 2 mm out on each side
    assert abs(offsets[right, 0].item()) < 0.3  # the right flank's landmarks were left out
    assert np.abs(offsets[:, 1]).max() < 0.3  # and no y pixel pulled anything


def test_the_camera_of_a_profile_photo_is_found_from_its_line_alone():
    shape, _, _, crest = ridge(bump=4.0)
    turn = np.radians(6.0)
    roll = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    true = replace(SIDE, rotation=roll @ SIDE.rotation, translation=np.array([12.0, -7.0, 408.0]))
    dense = np.stack(
        [
            np.interp(np.linspace(0, len(crest) - 1, 200), np.arange(len(crest)), shape[crest][:, k])
            for k in range(3)
        ],
        1,
    )
    line = project(true, dense)[0]
    rows = crest[2:-2]
    found, left = profile_camera(shape, rows, line, FRONT)
    assert left < 0.3 and found.azimuth_deg == 90.0
    assert np.abs(project(found, shape[rows])[0] - project(true, shape[rows])[0]).max() < 3.0  # px


def test_without_data_nothing_moves():
    flat, faces, mask, crest = ridge()
    assert not region_offsets(flat, faces, mask, crest, []).any()
