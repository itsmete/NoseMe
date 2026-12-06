"""Texture baking on flat scenes where every color is known (CPU, no assets), and the real stage's pace."""

import time

import numpy as np
import pytest

from noseme_ml.doctor import assets_dir
from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture import build_texel_map
from noseme_ml.texture.bake import TextureBaker, push_pull
from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN, OTHER

RED, GREEN, BLUE = (220, 30, 30), (30, 200, 30), (30, 30, 220)
# Camera on +Z looking back at the origin (OpenCV axes: x right, y down, z forward).
FLIP = np.diag([1.0, -1.0, -1.0])
DISTANCE, FOCAL, PHOTO = 400.0, 400.0, 200  # a 100 mm square at the origin fills the middle 100 px


def square(half_mm: float, z_mm: float, u0: float, u1: float):
    """A square facing +Z, mapped onto the UV strip u in [u0, u1], v in [0, 1]: (points, uv, faces)."""
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    points = np.c_[xy * half_mm, np.full(4, z_mm)]
    uv = np.c_[u0 + (xy[:, 0] + 1) / 2 * (u1 - u0), (xy[:, 1] + 1) / 2]
    return points, uv, np.array([[0, 1, 2], [0, 2, 3]])


def scene(*squares):
    points, uv, faces = [], [], []
    for p, t, f in squares:
        faces.append(f + sum(len(x) for x in points))
        points.append(p)
        uv.append(t)
    points, uv = np.concatenate(points), np.concatenate(uv)
    mesh = UVMesh(np.concatenate(faces), uv, np.arange(len(points)))
    return mesh, points, np.tile([0.0, 0.0, 1.0], (len(points), 1))


def pixel(x_mm: float, z_mm: float = 0.0) -> float:
    return x_mm * FOCAL / (DISTANCE - z_mm) + PHOTO / 2


def bake(mesh, points, normals, photo, size=64, classes=None):
    baker = TextureBaker(build_texel_map(mesh, size), mesh, points, normals, "cpu")
    seen = baker.add(photo, FLIP, np.array([0.0, 0.0, DISTANCE]), FOCAL, (PHOTO / 2, PHOTO / 2), classes)
    return baker.finish(), seen


def texel(texture, u: float, v: float) -> np.ndarray:
    size = texture.shape[0]
    return texture[int((1 - v) * size), int(u * size)].astype(int)


def test_every_covered_texel_sits_on_its_own_uv_position():
    mesh, _, _ = scene(square(50, 0, 0.25, 0.75))
    mesh = UVMesh(mesh.faces, mesh.uv * [1, 0.5] + [0, 0.25], mesh.source)  # the square uv [0.25, 0.75]^2
    texels = build_texel_map(mesh, 16)
    rows, cols = np.divmod(texels.index, 16)
    assert len(texels.index) == 64  # texel centers 4.5/16 to 11.5/16 on both axes
    np.testing.assert_allclose(texels.on_surface(mesh.uv), np.c_[(cols + 0.5) / 16, 1 - (rows + 0.5) / 16])


def test_push_pull_keeps_what_is_known_and_fills_the_rest_from_around_it():
    import torch

    rgb = torch.zeros(3, 8, 8)
    alpha = torch.zeros(1, 8, 8)
    rgb[:, :, :2], alpha[:, :, :2] = torch.tensor([1.0, 0.5, 0.0])[:, None, None], 1  # two known columns
    out = push_pull(rgb, alpha)
    want = np.broadcast_to([[[1.0]], [[0.5]], [[0.0]]], (3, 8, 8))
    np.testing.assert_allclose(out.numpy(), want, atol=1e-6)


def test_a_photo_bakes_back_onto_the_surface_it_shows():
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:, : PHOTO // 2], photo[:, PHOTO // 2 :] = RED, BLUE  # left of the square red, right blue
    texture, seen = bake(*scene(square(50, 0, 0, 1)), photo)
    assert seen > 0.5
    for v in (0.3, 0.5, 0.7):
        np.testing.assert_allclose(texel(texture, 0.3, v), RED, atol=3)
        np.testing.assert_allclose(texel(texture, 0.7, v), BLUE, atol=3)


def test_a_photo_that_is_off_the_head_is_shifted_back_by_its_landmarks():
    # The photo shows everything 6 px right of where the camera puts the square. Five landmarks say so.
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:, : PHOTO // 2 + 6], photo[:, PHOTO // 2 + 6 :] = RED, BLUE
    mesh, points, normals = scene(square(50, 0, 0, 1))
    corners = np.array([[0, 1, 2]] * 3 + [[0, 2, 3]] * 2)
    weights = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0.5, 0.5, 0]])
    spots = (weights[:, :, None] * points[corners]).sum(1)
    landmarks = np.c_[pixel(spots[:, 0]) + 6, pixel(-spots[:, 1])]
    camera = (FLIP, np.array([0.0, 0.0, DISTANCE]), FOCAL, (PHOTO / 2, PHOTO / 2))
    for anchors, want in ((None, RED), ((np.arange(5), corners, weights), BLUE)):
        baker = TextureBaker(build_texel_map(mesh, 64), mesh, points, normals, "cpu", anchors=anchors)
        baker.add(photo, *camera, None, landmarks)
        np.testing.assert_allclose(texel(baker.finish(), 0.53, 0.5), want, atol=3)


def test_a_second_photo_that_is_off_is_lined_up_with_the_first_by_what_both_show():
    import cv2

    from noseme_ml.texture.bake import BakeSettings

    # A fine random pattern on the square; the second photo shows it 4 px to the right.
    rng = np.random.default_rng(0)
    side, focal = 800, 1600.0  # the 100 mm square fills the middle 400 px
    noise = cv2.GaussianBlur(rng.random((side, side, 3)).astype(np.float32), (0, 0), 2.0)
    first = np.clip((noise - 0.5) * 6 + 0.5, 0, 1)
    first = (first * 255).astype(np.uint8)
    second = np.roll(first, 4, axis=1)
    mesh, points, normals = scene(square(50, 0, 0, 1))
    camera = (FLIP, np.array([0.0, 0.0, DISTANCE]), focal, (side / 2, side / 2))

    def baked(photos, **settings):
        baker = TextureBaker(
            build_texel_map(mesh, 512), mesh, points, normals, "cpu", BakeSettings(**settings)
        )
        for photo in photos:
            baker.add(photo, *camera)
        return baker.finish()[64:-64, 64:-64].astype(float)

    alone = baked([first])
    off = np.abs(baked([first, second], match_views=False) - alone).mean()
    lined_up = np.abs(baked([first, second]) - alone).mean()
    assert lined_up < 0.3 * off, (lined_up, off)


def test_a_part_hidden_behind_a_nearer_one_takes_no_color_from_it():
    # The front square hides the middle of the back one.
    back, front = square(50, 0, 0, 0.5), square(20, 30, 0.5, 1)
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:] = RED
    lo, hi = int(pixel(-20, 30)), int(np.ceil(pixel(20, 30)))
    photo[lo:hi, lo:hi] = GREEN
    texture, _ = bake(*scene(back, front), photo)
    np.testing.assert_allclose(texel(texture, 0.75, 0.5), GREEN, atol=3)  # the front square itself
    behind = texel(texture, 0.25, 0.5)  # the back square right behind it: filled from the red around
    assert behind[0] > 150 and behind[1] < 100, behind


def test_what_the_segmenter_calls_background_gives_no_color():
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:, : PHOTO // 2], photo[:, PHOTO // 2 :] = BLUE, RED  # blue: a wall the head is misplaced on
    classes = np.full((PHOTO, PHOTO), FACE_SKIN, np.uint8)
    classes[:, : PHOTO // 2] = BACKGROUND
    texture, _ = bake(*scene(square(50, 0, 0, 1)), photo, classes=classes)
    np.testing.assert_allclose(texel(texture, 0.3, 0.5), RED, atol=3)  # filled from the skin next to it


def test_a_surface_that_slopes_away_from_the_camera_does_not_hide_itself():
    # A square turned 60 degrees about the vertical. Across the 3 x 3 depth cells around a point (12 px,
    # 12 mm here) the square itself is up to 20 mm deeper at one end than at the other: that was read as
    # a nearer surface in front of it, in stripes. The square is wide (150 px in the photo) and its map
    # fine (2 texels per pixel), so every cell holds texels and the middle is well off the outline.
    mesh, points, normals = scene(square(150, 0, 0, 1))
    turn = np.array([[0.5, 0, 0.866], [0, 1, 0], [-0.866, 0, 0.5]])
    points, normals = points @ turn.T, normals @ turn.T
    baker = TextureBaker(build_texel_map(mesh, 512), mesh, points, normals, "cpu")
    photo = np.full((PHOTO, PHOTO, 3), 128, np.uint8)
    camera = (FLIP, np.array([0.0, 0.0, DISTANCE]), FOCAL, (PHOTO / 2, PHOTO / 2))
    baker.add(photo, *camera)
    middle = (np.abs(baker.points[:, :2].numpy()) < [10.0, 30.0]).all(1)
    weights = baker.weights[0][middle]
    assert weights.min() > 0, "hidden by itself"
    assert weights.min() > 0.8 * weights.max(), (weights.min(), weights.max())  # no stripes


def test_an_accessory_such_as_an_earring_gives_no_color():
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:] = RED
    photo[:, 60:90] = GREEN  # an earring on the left of the square
    classes = np.full((PHOTO, PHOTO), FACE_SKIN, np.uint8)
    classes[:, 60:90] = OTHER
    texture, _ = bake(*scene(square(50, 0, 0, 1)), photo, classes=classes)
    behind = texel(texture, 0.25, 0.5)  # under the earring: filled from the skin around
    assert behind[0] > 150 and behind[1] < 100, behind


def test_the_fill_has_the_same_color_on_both_sides_of_a_uv_seam():
    # One square, its two triangles in two UV islands that share the diagonal. Only the corner at +x -y
    # (red) and the one at -x +y (blue) are seen; the fill along the diagonal is unseen on both sides.
    points = np.array([[-50.0, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]])
    flat = np.c_[(points[:, :2] + 50) / 100]  # 0..1 across the square
    left = np.c_[0.05 + flat[:, 0] * 0.4, 0.05 + flat[:, 1] * 0.9]
    right = left + [0.5, 0.0]
    uv = np.concatenate([left[[0, 1, 2]], right[[0, 2, 3]]])
    mesh = UVMesh(np.array([[0, 1, 2], [3, 4, 5]]), uv, np.array([0, 1, 2, 0, 2, 3]))
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    classes = np.full((PHOTO, PHOTO), BACKGROUND, np.uint8)
    photo[110:, 110:], classes[110:, 110:] = RED, FACE_SKIN  # rows run down: +x -y is at the bottom right
    photo[:90, :90], classes[:90, :90] = BLUE, FACE_SKIN
    normals = np.tile([0.0, 0.0, 1.0], (6, 1))
    texture, _ = bake(mesh, points[mesh.source], normals, photo, classes=classes)

    def at(island: np.ndarray, x: float, y: float) -> np.ndarray:  # the texel at (x, y) mm in that island
        return texel(texture, island[0, 0] + (x + 50) / 100 * 0.4, island[0, 1] + (y + 50) / 100 * 0.9)

    near_red, near_blue = at(left, 3, -3), at(right, -3, 3)  # 8 mm apart, across the diagonal
    assert np.abs(at(left, 40, -40) - at(right, -40, 40)).max() > 150  # the seen corners differ
    assert np.abs(near_red - near_blue).max() < 25, (near_red, near_blue)


def test_a_hollow_no_photo_sees_comes_out_darker_than_an_open_surface():
    # A small square under a wide lid 5 mm above it, facing it, and the same square in the open.
    hollow, lid, open_ = square(20, 0, 0, 0.3), square(60, 5, 0.35, 0.65), square(20, 0, 0.7, 1)
    open_ = (open_[0] + [200.0, 0, 0], *open_[1:])
    mesh, points, normals = scene(hollow, lid, open_)
    normals[4:8] = [0.0, 0.0, -1.0]  # the lid faces down, into the hollow
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    classes = np.full((PHOTO, PHOTO), BACKGROUND, np.uint8)  # nothing is seen: everything is fill
    texture, _ = bake(mesh, points, normals, photo, classes=classes)
    inside, outside = texel(texture, 0.15, 0.5), texel(texture, 0.85, 0.5)
    assert inside.sum() < 0.5 * outside.sum(), (inside, outside)


def test_a_bright_spot_on_an_eyeball_is_painted_over_and_the_iris_kept():
    iris, spot = (70, 45, 30), (250, 250, 250)
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:] = iris
    photo[97:103, 117:123] = spot  # a 6 mm reflection at x = 20 mm, y = 0
    mesh, points, normals = scene(square(50, 0, 0, 1))
    baker = TextureBaker(
        build_texel_map(mesh, 64), mesh, points, normals, "cpu", regions={"eyeballs": np.ones(len(points))}
    )
    baker.add(photo, FLIP, np.array([0.0, 0.0, DISTANCE]), FOCAL, (PHOTO / 2, PHOTO / 2))
    texture = baker.finish()
    np.testing.assert_allclose(texel(texture, 0.7, 0.5), iris, atol=25)  # where the spot was
    np.testing.assert_allclose(texel(texture, 0.3, 0.5), iris, atol=5)


def test_the_eyeball_is_shaded_under_its_upper_lid_and_the_lid_along_its_edge():
    import torch

    # An eyeball (a square, 20 mm) around x = 20 and a lid (8 mm) in front of its upper part, y from 2 to 10.
    ball, lid = square(10, 0, 0, 0.5), square(4, 3, 0.5, 1)
    mesh, points, normals = scene(ball, lid)
    points = points + np.r_[np.tile([20.0, 0, 0], (4, 1)), np.tile([20.0, 6, 0], (4, 1))]
    regions = {"eyeballs": np.r_[np.ones(4), np.zeros(4)], "eyes": np.ones(8)}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    out = torch.ones(len(baker.index), 3)
    on_ball = baker.regions["eyeballs"]
    axes = (torch.tensor(a) for a in ([20.0, 0, 0], [0.0, 0, 1], [1.0, 0, 0], [0.0, -1, 0]))
    baker._shade_under_lids(out, on_ball, baker.regions["eyes"] & ~on_ball, *axes)
    shade = (baker._image(out).mean(0).numpy() * 255).astype(np.uint8)[..., None]

    def at(x_mm, y_mm, on_lid=False):  # the brightness (0..1) of the ball or the lid at a point
        u, v = (0.5 + (x_mm - 16) / 16, (y_mm - 2) / 8) if on_lid else ((x_mm - 10) / 40, (y_mm + 10) / 20)
        return texel(shade, u, v)[0] / 255

    assert at(20, 1.5) < 0.6 < 0.9 < at(20, -5)  # dark right under the lid, plain well below it
    assert at(20, 1.5) < at(20, 0) < at(20, -2)  # and the shadow fades
    assert at(20, 2.3, on_lid=True) < 0.85 < 0.95 < at(20, 8, on_lid=True)  # the lash line on the lid's edge


def test_the_white_of_the_eye_is_not_greyed_by_the_lids_shade():
    import torch

    # The same eyeball, all of it white, with a lid over its upper part (y above 2) and one over its
    # lower part (y below -2): an opening of 4 mm, all of it in the lids' shade.
    ball, upper, lower = square(10, 0, 0, 0.4), square(10, 3, 0.4, 0.7), square(10, 3, 0.7, 1)
    mesh, points, normals = scene(ball, upper, lower)
    points = points + np.repeat([[20.0, 0, 0], [20.0, 12, 0], [20.0, -12, 0]], 4, axis=0)
    regions = {"eyeballs": np.r_[np.ones(4), np.zeros(8)], "eyes": np.ones(12)}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    on_ball = baker.regions["eyeballs"]
    lids = baker.regions["eyes"] & ~on_ball
    axes = [torch.tensor(a) for a in ([20.0, 0, -12], [0.0, 0, 1], [1.0, 0, 0], [0.0, -1, 0])]

    def shaded(white):  # the ball's brightness (0..1) at x = 20 and y mm
        out = torch.ones(len(baker.index), 3)
        baker._shade_under_lids(out, on_ball, lids, *axes, white)
        image = (baker._image(out).mean(0).clamp(0, 1).numpy() * 255).astype(np.uint8)[..., None]
        return lambda y_mm: texel(image, 0.2, (y_mm + 10) / 20)[0] / 255

    grey, white = shaded(None), shaded(torch.ones(int(on_ball.sum())))
    assert grey(0) < 0.93 < 0.97 < white(0)  # the middle of the opening is the white itself again
    assert white(1.7) < white(1.0) < white(0)  # and the shade under the upper lid is still there
    assert white(1.9) < 0.6 < white(7) < white(0)  # far under the lid it is the white, a little dimmer


def test_the_lower_lids_margin_is_a_dim_crease_and_never_a_pale_band():
    import torch

    # An eyeball (a square, 20 mm) and a lower lid as wide lying on it, y from -22 to -2: its rim, at y = -2,
    # was painted pale, as a photo's wet rim would paint it.
    ball, lid = square(10, 0, 0, 0.5), square(10, 0.3, 0.5, 1)
    mesh, points, normals = scene(ball, lid)
    points = points + np.r_[np.tile([20.0, 0, 0], (4, 1)), np.tile([20.0, -12, 0], (4, 1))]
    regions = {"eyeballs": np.r_[np.ones(4), np.zeros(4)], "eyes": np.ones(8)}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    on_ball = baker.regions["eyeballs"]
    lids = baker.regions["eyes"] & ~on_ball
    out = torch.full((len(baker.index), 3), 0.6)
    out[lids & (baker.points[:, 1] > -4.5)] = 1.0
    # The ball's middle is far behind it: the flat square is then a ball's surface, and the lid lies on it.
    axes = (torch.tensor(a) for a in ([20.0, 0, -1000], [0.0, 0, 1], [1.0, 0, 0], [0.0, -1, 0]))
    baker._shade_under_lids(out, on_ball, lids, *axes)
    shade = (baker._image(out).mean(0).numpy() * 255).astype(np.uint8)[..., None]

    def at(y_mm):  # the brightness (0..1) of the lid at x = 20
        return texel(shade, 0.75, (y_mm + 22) / 20)[0] / 255

    assert at(-2.4) < at(-3.5) < at(-4.4) < 0.6  # darkest at the eye, and nowhere brighter than the skin
    assert at(-2.4) < 0.4
    assert abs(at(-9.5) - 0.6) < 0.02  # the skin below is as it was


def test_the_iris_goes_where_the_photo_shows_it_between_the_corners_and_lids():
    import torch

    # The head's eye opening: corners at x = -10 and 10 mm, lids at y = 10 and -10. In the photo the iris
    # sits three quarters of the way from the first corner to the second, halfway between the lids.
    mesh, points, normals = scene(square(10, 0, 0, 1))
    corners = np.array([[0, 2, 3], [0, 1, 2], [0, 2, 3], [0, 1, 2]])
    weights = np.array([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0]])
    anchors = (np.array([33, 133, 159, 145]), corners, weights)
    baker = TextureBaker(build_texel_map(mesh, 64), mesh, points, normals, "cpu", anchors=anchors)
    marks = torch.zeros(478, 2)
    marks[[33, 133, 159, 145, 468]] = torch.tensor([[40.0, 50], [60, 50], [50, 45], [50, 55], [55, 50]])
    baker.eye_view = {
        "rotation": torch.tensor(FLIP, dtype=torch.float32),
        "translation": torch.tensor([0.0, 0.0, DISTANCE]),
        "focal": FOCAL,
        "center": (PHOTO / 2, PHOTO / 2),
        "landmarks": marks,
    }
    middle, camera = torch.tensor([0.0, 0.0, -12.0]), torch.tensor([0.0, 0.0, DISTANCE])
    gaze = baker._gaze(0, middle, torch.tensor(12.0), camera)
    spot = middle + 12 * gaze  # on the ball, seen by the camera at x = 5 mm of the opening
    assert abs(float(spot[0] / (DISTANCE - spot[2]) * DISTANCE) - 5.0) < 0.1 and abs(float(spot[1])) < 0.1


def test_the_underside_of_the_chin_is_filled_from_lit_skin_not_from_the_shadow_at_its_rim():
    import torch

    # Lit skin (a square facing the light) and the jaw's underside (a second one, facing down), which the
    # photos show only at its rim, in the chin's shadow. Apart in the UV map: no edge between their colors.
    mesh, points, normals = scene(square(20, 0, 0, 0.4), square(20, 0, 0.6, 1))
    points[4:] = np.c_[points[4:, 0] + 50, np.full(4, -60.0), points[4:, 1]]  # level, 60 mm lower
    normals = np.r_[normals[:4], np.tile([0.0, -1.0, 0.0], (4, 1))]
    regions = {"beard": np.r_[1.0, 1, 0, 0, 1, 1, 1, 1]}  # the lit square's lower half (the chin) too
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    underside = baker.normals[:, 1] < -0.5
    rim = underside & (baker.points[:, 0] < 45)  # the part of the underside that the photos show
    color = torch.full((len(baker.index), 3), 0.6)
    color[underside] = 0.3
    out = baker._with_fill(color, (~underside | rim).float(), torch.zeros(len(baker.index)))
    unseen = underside & (baker.points[:, 0] > 55)
    shade = baker._on_texels(baker._shade())[unseen].mean()  # a flat square counts as half open
    assert out[unseen].mean() > 0.55 * shade, float(out[unseen].mean())  # the skin's 0.6, not the 0.3
    assert out[rim].mean() > 0.5, float(out[rim].mean())  # and the shadow is taken off what is seen


def test_the_beard_zone_takes_in_the_skin_under_the_chin_that_faces_down():
    from noseme_ml.texture.bake import under_chin

    # A jaw vertex in the zone, then neck vertices: under the chin (facing down), the throat (facing
    # forward), and one facing down but far off.
    vertices = np.array([[0.0, 0, 0], [0, -5, -20], [0, -30, -30], [0, -5, -80]])
    normals = np.array([[0.0, 0, 1], [0, -1, 0], [0, -0.2, 0.98], [0, -1, 0]])
    zone, neck = np.array([True, False, False, False]), np.array([False, True, True, True])
    assert under_chin(vertices, normals, neck, zone).tolist() == [True, True, False, False]


def test_only_rough_and_dark_skin_in_the_beard_zone_counts_as_beard(monkeypatch):
    import torch

    # Plain skin (a square) and the beard zone (a second one), both seen in full.
    mesh, points, normals = scene(square(20, 0, 0, 0.5), square(20, 0, 0.5, 1))
    points = points + np.r_[np.zeros((4, 3)), np.tile([50.0, 0, 0], (4, 1))]
    regions = {"beard": np.r_[np.zeros(4), np.ones(4)]}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    zone, count = baker.regions["beard"], len(baker.index)
    found = {}
    monkeypatch.setattr(
        baker, "_prior", lambda region, seen, material, share: found.update({region: material}) or np.zeros(8)
    )

    def beard_share(tone, grain):  # of the zone, painted in this tone with this much grain
        noise = torch.rand(count, 1, generator=torch.Generator().manual_seed(0)) - 0.5
        color = (0.6 + 0.02 * noise).expand(-1, 3).clone()  # skin with faint pores
        color[zone] = (tone + grain * noise[zone]).expand(-1, 3)
        baker._with_fill(color, torch.ones(count), torch.zeros(count))
        return float(found["beard"][zone].mean())

    assert beard_share(0.35, 0.3) > 0.9  # stubble: rough and darker than the skin
    assert beard_share(0.7, 0.3) < 0.1  # a lit chin's pores and shine: rough, but brighter
    assert beard_share(0.55, 0.05) < 0.1  # a smooth photo's shadow: darker, but hardly rougher


def test_quilted_beard_squares_keep_the_way_the_stubble_grows():
    import torch

    mesh, points, normals = scene(square(40, 0, 0, 1))
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu")
    rows = torch.arange(256, dtype=torch.float32)
    lines = (0.5 + 0.2 * torch.sin(rows * 2 * torch.pi / 6))[:, None].expand(256, 256)  # across the map
    color, weight = lines.expand(3, -1, -1).clone(), torch.ones(1, 256, 256)

    def turned(detail):  # share of the detail's change that runs along the map's rows, not down them
        lum = detail.mean(0)
        gx, gy = (lum[8:-8, 9:-7] - lum[8:-8, 7:-9]) ** 2, (lum[9:-7, 8:-8] - lum[7:-9, 8:-8]) ** 2
        return float(gx.sum() / (gx.sum() + gy.sum()))

    assert turned(baker._detail_quilt(color, weight, 0, turn_deg=15.0)) < 0.1
    assert turned(baker._detail_quilt(color, weight, 0)) > 0.3  # skin and hair: turned any way


def test_the_beard_takes_its_grain_from_the_cheeks_not_from_the_chin(monkeypatch):
    import torch

    # Two squares of the beard zone, both seen in full: a cheek (facing sideways) and the chin (forward).
    mesh, points, normals = scene(square(20, 0, 0, 0.5), square(20, 0, 0.5, 1))
    points = points + np.r_[np.zeros((4, 3)), np.tile([50.0, 0, 0], (4, 1))]
    normals[:4] = [1.0, 0, 0]
    regions = {"beard": np.ones(8)}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    count, sources = len(baker.index), []

    def quilt(color, weight, seed=0, turn_deg=None):
        if turn_deg is not None:
            sources.append(baker._at_texels(weight)[:, 0])
        return torch.zeros_like(color)

    monkeypatch.setattr(baker, "_detail_quilt", quilt)
    noise = torch.rand(count, 1, generator=torch.Generator().manual_seed(0)) - 0.5
    baker._with_fill((0.35 + 0.3 * noise).expand(-1, 3).clone(), torch.ones(count), torch.zeros(count))
    cheek = baker.normals[:, 0] > 0.5
    assert sources[0][cheek].min() > 0.99 and sources[0][~cheek].max() < 0.01


def test_the_jaw_s_stubble_goes_on_under_the_chin_that_no_photo_shows_well():
    import torch

    # Plain skin, the jaw (beard zone, facing forward) and the underside of the chin (beard zone, facing
    # down, lower), which the photos show only at a slant: a little, dim and smooth.
    mesh, points, normals = scene(square(20, 0, 0, 0.33), square(20, 0, 0.34, 0.66), square(20, 0, 0.67, 1))
    points = points + np.r_[np.tile([-50.0, 0, 0], (4, 1)), np.zeros((4, 3)), np.tile([0, -60.0, 0], (4, 1))]
    normals[8:] = [0.0, -1, 0]
    regions = {"beard": np.r_[np.zeros(4), np.ones(8)]}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    count = len(baker.index)
    under = baker.normals[:, 1] < -0.5
    jaw = (baker.points[:, 0].abs() < 30) & ~under
    noise = torch.rand(count, 1, generator=torch.Generator().manual_seed(0)) - 0.5
    seen = torch.where(under, 0.3, 1.0)

    def underside(tone, grain):  # its mean, with the jaw painted in this tone with this much grain
        color = (0.6 + 0.02 * noise).expand(-1, 3).clone()
        color[jaw] = (tone + grain * noise[jaw]).expand(-1, 3)
        color[under] = (0.45 + 0.02 * noise[under]).expand(-1, 3)
        return float(baker._with_fill(color, seen, torch.zeros(count))[under].mean())

    assert underside(0.35, 0.3) < 0.45  # stubble on the jaw: the jaw's look goes on
    assert underside(0.6, 0.02) > 0.5  # a shaven jaw: skin


def test_padding_gives_the_gap_next_to_each_island_that_island_s_own_border_color():
    # Two squares side by side in space (so no outline between them), apart in the UV map.
    left, right = square(45, 0, 0, 0.45), square(45, 0, 0.55, 1)
    left, right = (left[0] - [45.0, 0, 0], *left[1:]), (right[0] + [45.0, 0, 0], *right[1:])
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:, :85], photo[:, 85:100], photo[:, 100:] = RED, GREEN, BLUE  # a green border on the left island
    texture, _ = bake(*scene(left, right), photo)
    # 64 texels: columns 0-28 are the left island, 35-63 the right one, 29-34 the gap.
    np.testing.assert_allclose(texel(texture, 29.5 / 64, 0.5), GREEN, atol=8)
    np.testing.assert_allclose(texel(texture, 34.5 / 64, 0.5), BLUE, atol=8)


@pytest.mark.assets
def test_the_texture_stage_reports_progress_at_least_once_a_second(monkeypatch):
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    from noseme_ml.fit.camera import look_at
    from noseme_ml.fit.result import ViewCamera
    from noseme_ml.pipeline.fit import HeadFit
    from noseme_ml.pipeline.models import load_models
    from noseme_ml.pipeline.run import Job, _texture

    models = load_models()
    rng = np.random.default_rng(0)
    views, cameras, images = ("front", "right45", "left45"), [], {}
    for view, azimuth in zip(views, (0, -45, 45), strict=True):
        rot, trans = (x.double().numpy() for x in look_at(azimuth, 450.0))
        cameras.append(ViewCamera(rot, trans, 1540.0, (768.0, 1024.0), (1536, 2048), azimuth, 0.0))
        images[view] = rng.integers(0, 255, (2048, 1536, 3), dtype=np.uint8)
    fit = HeadFit(models.mean_head_mm, cameras=tuple(cameras))
    job = Job(capture=None, out_dir=None, models=models, fit=fit)
    job.views, job.images = list(views), images

    stamps = [time.perf_counter()]
    for _ in _texture(job):
        stamps.append(time.perf_counter())
    stamps.append(time.perf_counter())
    assert job.texture.shape == (2048, 2048, 3)
    assert max(np.diff(stamps)) < 1.0


def test_the_nose_s_underside_takes_the_lit_tip_s_tone_and_its_nostrils_are_dark():
    import torch

    # The nose's lit front (a square facing the camera) and its underside (a second one, facing down, out
    # of the photos' sight, in shadow), half of which is a nostril's inside.
    mesh, points, normals = scene(square(20, 0, 0, 0.4), square(20, 0, 0.6, 1))
    points[4:] = np.c_[points[4:, 0] + 50, np.full(4, -60.0), points[4:, 1] - 25]  # lower, behind the tip
    normals = np.r_[normals[:4], np.tile([0.0, -1.0, 0.0], (4, 1))]
    regions = {"nose": np.ones(8), "nostrils": np.r_[0.0, 0, 0, 0, 1, 1, 0, 0]}
    baker = TextureBaker(build_texel_map(mesh, 256), mesh, points, normals, "cpu", regions=regions)
    underside = baker.normals[:, 1] < -0.5
    assert (baker.nose_under[underside] > 0.99).all() and (baker.nose_under[~underside] == 0).all()
    # A photo that sees the underside at a slant gives it nothing; one from below does.
    slant, square_on = torch.full_like(baker.nose_under, 0.3), torch.full_like(baker.nose_under, 0.9)
    assert (baker._nose_facing(slant)[underside] == 0).all()
    assert (baker._nose_facing(slant)[~underside] == 1).all()
    assert (baker._nose_facing(square_on) == 1).all()
    color = torch.full((len(baker.index), 3), 0.7)
    color[underside] = 0.3
    out = baker._nose_underside(color, (~underside).float())
    skin = underside & (baker.nostrils < 0.05)
    hole = underside & (baker.nostrils > 0.95)
    assert out[skin].mean() > 0.6 * 0.7, float(out[skin].mean())  # the tip's 0.7, a little shaded; not 0.3
    assert out[hole].max() < 0.7 * 0.15, float(out[hole].max())  # dark inside
    assert torch.allclose(out[~underside], color[~underside])  # the front is left as it is


def test_an_ear_reads_the_photo_s_own_ear_a_few_mm_off_the_fitted_one():
    # The fitted ear: a 30 mm square at x = 20..50 mm, pixels 120..150. The photo's ear is 6 px further
    # right, skin on background, green in its left half and blue in its right half.
    points, uv, faces = square(15, 0, 0, 1)
    mesh = UVMesh(faces, uv, np.arange(4))
    points = points + [35.0, 0.0, 0.0]
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    classes = np.full((PHOTO, PHOTO), BACKGROUND, np.uint8)
    photo[85:115, 126:141], photo[85:115, 141:156], classes[85:115, 126:156] = GREEN, BLUE, FACE_SKIN
    regions = {"ears": np.ones(4)}
    baker = TextureBaker(build_texel_map(mesh, 64), mesh, points, normals, "cpu", regions=regions)
    baker.add(photo, FLIP, np.array([0.0, 0.0, DISTANCE]), FOCAL, (PHOTO / 2, PHOTO / 2), classes)
    texture = baker.finish()
    left, right = texel(texture, 0.35, 0.5), texel(texture, 0.6, 0.5)  # unmoved, 0.6 would still be green
    assert left[1] > 150 and left[2] < 100, left
    assert right[2] > 150 and right[1] < 100, right


def test_a_mask_edge_in_a_coarse_photo_fades_smoothly_on_the_ear_not_in_steps_of_its_pixels():
    import torch

    from noseme_ml.texture.bake import _soft_mask

    # Skin right of a slanted edge in a coarse photo (1 px per mm). Points just inside the edge, along it,
    # take the same weight wherever they fall between the pixels' centers; read pixel by pixel they jumped.
    rows, cols = np.mgrid[0:40, 0:40]
    skin = torch.as_tensor(cols > 0.5 * rows + 10, dtype=torch.float32)
    y = torch.linspace(8, 30, 200)
    x = 0.5 * y + 10.5 + 1.5  # 1.5 px inside the edge
    along = _soft_mask(skin, x, y, 0.5, (0.6, 0.97))
    assert float(along.min()) > 0.2 and float(along.max() - along.min()) < 0.12, along
    deep, outside = _soft_mask(skin, x + 4, y, 0.5, (0.6, 0.97)), _soft_mask(skin, x - 3, y, 0.5, (0.6, 0.97))
    assert float(deep.min()) > 0.99 and float(outside.max()) == 0.0


def test_an_ear_takes_its_tone_only_from_the_photos_that_showed_it():
    import torch

    mesh, points, normals = scene(square(15, 0, 0, 1))
    regions = {"ears": np.ones(4)}
    baker = TextureBaker(build_texel_map(mesh, 16), mesh, points, normals, "cpu", regions=regions)
    n = len(baker.index)
    seen, no, yes = torch.full((n,), 0.5), torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)
    # The front photo sees the ear edge on (it did not find it), the side one found it: only that one counts.
    baker.ear_weights, baker.ear_found = [seen, seen], [no, yes]
    samples = baker._ear_samples()
    assert float(samples[0].max()) == 0.0 and float(samples[1].min()) == 0.5
    # Where no photo found it, every photo's skin gives its tone as before.
    baker.ear_found = [no, no]
    assert float(baker._ear_samples().min()) == 0.5


def ear_baker(size: int):
    mesh, points, normals = scene(square(50, 0, 0, 1))
    regions = {"ears": np.ones(4)}
    baker = TextureBaker(build_texel_map(mesh, size), mesh, points, normals, "cpu", regions=regions)
    return baker, (baker.index % size).float(), (baker.index // size).float()


def test_where_an_ear_s_photo_part_ends_its_colors_run_on_into_the_fill_not_in_a_sawtooth():
    import torch

    size = 128
    baker, x, y = ear_baker(size)
    # The photo's part ends along a sawtooth, 4 texels deep; its colors are lighter than the fill's.
    seen = (x < 64 + 4 * ((y // 4) % 2)).float()
    color, fill = torch.full((len(x), 3), 0.8), torch.full((len(x), 3), 0.5)
    fill = baker._ear_tint(color, seen, fill, torch.ones_like(seen))
    seen = baker._ear_seam(seen)
    image = torch.zeros(size * size)
    image[baker.index] = (seen[:, None] * color + (1 - seen[:, None]) * fill)[:, 0]
    image = image.view(size, size)[16:112, 24:104]  # away from the square's edges
    assert float((image[:, 1:] - image[:, :-1]).abs().max()) < 0.03  # across it: no step
    assert float((image.max(0).values - image.min(0).values).max()) < 0.02  # along it: no teeth


def test_the_part_of_an_ear_its_photo_shows_as_hair_is_filled_with_hair():
    import torch

    baker, x, y = ear_baker(128)
    sight = torch.ones_like(x)
    baker.ear_sight, baker.ear_hair = [sight], [sight * (y < 64)]  # hair above, skin below
    hairy = baker._ear_hair(torch.zeros_like(x))
    assert float(hairy[(y < 40) & (y > 16)].min()) > 0.99
    assert float(hairy[(y > 88) & (y < 112)].max()) < 0.01
    # Where a photo shows the ear's skin (left), it ends in skin: the hair starts 0.5 to 1 mm further on.
    seen = (x < 40).float()
    hairy = baker._ear_hair(seen)[(y < 40) & (y > 16)]
    column = x[(y < 40) & (y > 16)]
    assert float(hairy[column < 45].max()) == 0.0 and float(hairy[column > 54].min()) > 0.99


def test_two_photos_lit_differently_meet_on_an_ear_in_the_light_between_them():
    import torch

    baker, x, y = ear_baker(128)
    # One photo sees the left two thirds of the ear, the other the right two thirds, 1.3 times as bright.
    first, second = (x < 85).float(), (x > 43).float()
    colors = torch.stack([torch.full((len(x), 3), 0.5), torch.full((len(x), 3), 0.65)])
    matched = baker._ear_exposure(colors, torch.stack([first, second]))
    middle = (x > 50) & (x < 78)
    ratio = matched[1, middle, 0] / matched[0, middle, 0]
    assert float((ratio - 1).abs().max()) < 0.1, ratio  # was 1.3: no line where they meet
