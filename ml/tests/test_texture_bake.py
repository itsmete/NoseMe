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


def test_an_accessory_such_as_an_earring_gives_no_color():
    photo = np.zeros((PHOTO, PHOTO, 3), np.uint8)
    photo[:] = RED
    photo[:, 60:90] = GREEN  # an earring on the left of the square
    classes = np.full((PHOTO, PHOTO), FACE_SKIN, np.uint8)
    classes[:, 60:90] = OTHER
    texture, _ = bake(*scene(square(50, 0, 0, 1)), photo, classes=classes)
    behind = texel(texture, 0.25, 0.5)  # under the earring: filled from the skin around
    assert behind[0] > 150 and behind[1] < 100, behind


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
