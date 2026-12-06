"""The skin's normal map, on a 100 mm square with one UV island and a 256 texel texture."""

import numpy as np
import pytest

from noseme_ml.export import load_uv_mesh
from noseme_ml.texture import build_texel_map
from noseme_ml.texture.skin_normals import SkinNormalSettings, skin_normal_map, skin_weights

SQUARE_OBJ = "vt 0.05 0.05\nvt 0.95 0.05\nvt 0.95 0.95\nvt 0.05 0.95\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
SQUARE_MM = np.array([[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], dtype=float)
SIZE = 256
FLAT = (128, 128, 255)
MIDDLE = slice(40, 216)  # rows or columns well inside the island


@pytest.fixture(scope="module")
def square(tmp_path_factory):
    path = tmp_path_factory.mktemp("square") / "template.obj"
    path.write_text(SQUARE_OBJ)
    mesh = load_uv_mesh(path)
    return mesh, build_texel_map(mesh, SIZE)


def grey(lum: np.ndarray) -> np.ndarray:
    return np.repeat((np.clip(lum, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)


def normals(square, texture, settings=None, weights=None):
    mesh, texels = square
    weights = np.ones(4) if weights is None else weights
    out = skin_normal_map(texture, texels, mesh, SQUARE_MM, weights, "cpu", size=SIZE, settings=settings)
    return out, None if out is None else out.astype(float) / 255 * 2 - 1


def test_darker_stripes_go_in_and_the_map_has_plus_y_up_the_image(square):
    stripes = 0.6 * (1 + 0.15 * np.sin(2 * np.pi * np.arange(SIZE) / 6))
    for axis in (1, 0):  # stripes across the columns (x), then across the rows (y)
        lum = np.broadcast_to(stripes[None, :] if axis == 1 else stripes[:, None], (SIZE, SIZE))
        _, n = normals(square, grey(lum))
        brighter = np.gradient(lum, axis=axis)[MIDDLE, MIDDLE].ravel()
        # Into a dark stripe the surface goes down: along +x the normal leans back (-x); down the rows
        # it leans up the image, which is the map's +y.
        if axis == 1:
            assert np.corrcoef(n[MIDDLE, MIDDLE, 0].ravel(), -brighter)[0, 1] > 0.5
            assert np.abs(n[MIDDLE, MIDDLE, 1]).max() < 0.02
        else:
            assert np.corrcoef(n[MIDDLE, MIDDLE, 1].ravel(), brighter)[0, 1] > 0.5
            assert np.abs(n[MIDDLE, MIDDLE, 0]).max() < 0.02
        assert 0.02 < np.abs(n[MIDDLE, MIDDLE, :2]).max() < 0.5  # a relief, and a subtle one


def test_a_dark_spot_is_a_pit_whose_sides_face_its_middle(square):
    lum = np.full((SIZE, SIZE), 0.6)
    lum[127:130, 127:130] = 0.4
    _, n = normals(square, grey(lum), SkinNormalSettings(rough=(100.0, 200.0)))

    assert n[128, 130, 0] < -0.02 and n[128, 126, 0] > 0.02  # right of it leans left, left of it right
    assert n[126, 128, 1] < -0.02 and n[130, 128, 1] > 0.02  # above it leans down, below it up


def test_light_spots_never_become_bumps(square):
    lum = np.full((SIZE, SIZE), 0.6)
    for r, c in ((60, 60), (128, 128), (190, 100)):
        lum[r : r + 3, c : c + 3] = 0.95  # highlights
    out, _ = normals(square, grey(lum))

    assert np.abs(out.astype(int) - FLAT).max() <= 1


def test_flat_off_the_island_and_at_its_edges(square):
    rng = np.random.default_rng(0)
    out, _ = normals(square, grey(0.6 + 0.05 * rng.standard_normal((SIZE, SIZE))))

    _, texels = square
    cover = np.zeros(SIZE * SIZE, bool)
    cover[texels.index] = True
    cover = cover.reshape(SIZE, SIZE)
    edge = cover & ~(
        np.roll(cover, 1, 0) & np.roll(cover, -1, 0) & np.roll(cover, 1, 1) & np.roll(cover, -1, 1)
    )
    assert (out[~cover] == FLAT).all() and (out[edge] == FLAT).all()
    assert (out[MIDDLE, MIDDLE] != FLAT).any(axis=-1).mean() > 0.5


def test_no_skin_no_map(square):
    texture = grey(np.full((SIZE, SIZE), 0.6))
    assert normals(square, texture, weights=np.zeros(4))[0] is None


def test_weights_are_off_on_the_scalp_and_eyes_low_on_the_lips_and_fade_in():
    x = np.array([0.0, 2.0, 20.0, 40.0, 60.0, 80.0])
    vertices = np.stack([x, np.zeros(6), np.zeros(6)], 1)
    at = lambda *i: np.isin(np.arange(6), i)  # noqa: E731
    masks = {"left_eyeball": at(5), "right_eyeball": at(), "eye_region": at(4), "lips": at(3)}

    w = skin_weights(vertices, masks, scalp=at(0))

    assert w[0] == 0 and w[5] == 0  # the scalp, an eyeball
    assert 0 < w[1] < 0.5  # 2 mm from the scalp: fading in
    assert w[2] == 1  # 20 mm from every region
    assert w[3] == pytest.approx(SkinNormalSettings().lips)
    assert w[4] == pytest.approx(SkinNormalSettings().eyes)  # around the eye, 20 mm off the eyeball
