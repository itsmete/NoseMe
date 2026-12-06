"""SMIRK's head refined by VGGT's points, with stand-ins: the switch, the crop, the points, the fit of the
offsets, the weights file, the loading and the fallback when VGGT is absent.

No test here needs VGGT's weights or code, except the one marked ``assets`` and ``gpu``.
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from noseme_ml.doctor import assets_dir
from noseme_ml.fit import smirk, vggt
from noseme_ml.pipeline import fit as seam

FAKE_VGGT = """
import torch
from huggingface_hub import PyTorchModelHubMixin


class VGGT(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, enable_camera=True, enable_point=True, enable_depth=True, enable_track=True):
        super().__init__()
        assert not (enable_camera or enable_depth or enable_track) and enable_point
        self.aggregator = torch.nn.Linear(3, 3)
        self.point_head = torch.nn.Linear(3, 3)

    def forward(self, images):
        assert images.dtype == torch.bfloat16 and images.shape[1:] == (3, 518, 518)
        rows, cols = torch.meshgrid(torch.arange(518.0), torch.arange(518.0), indexing="ij")
        grid = torch.stack([cols, rows, torch.ones_like(rows)], -1)  # x, y and z = 1 under every pixel
        world = self.point_head(grid)[None].repeat(len(images), 1, 1, 1)[None]
        conf = 1.0 + cols[None, None].repeat(1, len(images), 1, 1)
        return {"world_points": world, "world_points_conf": conf}
"""


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Each test starts with no VGGT loaded, no SMIRK, no switch, and leaves ``sys.path`` and the modules as
    found."""
    monkeypatch.delenv(vggt.ENV, raising=False)
    monkeypatch.setattr(vggt, "_LOADED", {})
    monkeypatch.setattr(smirk, "_LOADED", {"smirk": None})  # SMIRK counts as absent: never the real one here
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [m for m in sys.modules if m == "vggt" or m.startswith("vggt.")]:
        monkeypatch.delitem(sys.modules, name)
    yield
    for name in [m for m in sys.modules if m == "vggt" or m.startswith("vggt.")]:
        del sys.modules[name]


def write_safetensors(path: Path, tensors: dict) -> None:
    """The safetensors format by hand: 8 bytes of header length, the JSON header, the raw data."""
    names = {torch.float32: "F32", torch.bfloat16: "BF16", torch.int64: "I64", torch.float16: "F16"}
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes() if tensor.numel() else b""
        where = [offset, offset + len(raw)]
        header[name] = {"dtype": names[tensor.dtype], "shape": list(tensor.shape), "data_offsets": where}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text + b"".join(blobs))


@pytest.fixture
def vggt_assets(tmp_path, monkeypatch) -> Path:
    """An assets folder with a stand-in VGGT: code whose network is two small layers, its weights, an einops
    in ``vggt/pylib`` when none is installed, and FLAME masks with a face."""
    import pickle

    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    (tmp_path / vggt.REPO / "vggt" / "models").mkdir(parents=True)
    for folder in ("vggt", "vggt/models"):
        (tmp_path / vggt.REPO / folder / "__init__.py").write_text("")
    (tmp_path / vggt.REPO / "vggt" / "models" / "vggt.py").write_text(FAKE_VGGT)
    (tmp_path / vggt.PYLIB / "einops").mkdir(parents=True)
    (tmp_path / vggt.PYLIB / "einops" / "__init__.py").write_text("")
    weights = {
        "aggregator.weight": torch.eye(3),
        "aggregator.bias": torch.zeros(3),
        "point_head.weight": torch.eye(3) * 0.01,  # VGGT's scale is its own
        "point_head.bias": torch.zeros(3),
        "camera_head.weight": torch.zeros(2),  # not read
    }
    (tmp_path / "vggt" / "weights").mkdir()
    write_safetensors(tmp_path / vggt.WEIGHTS, weights)
    (tmp_path / "flame").mkdir()
    with open(tmp_path / "flame" / "FLAME_masks.pkl", "wb") as fh:
        pickle.dump({"face": np.arange(10)}, fh, protocol=2)
    return tmp_path


def photo(width=600, height=800) -> np.ndarray:
    """Red holds the column and green the row of each pixel (both modulo 256)."""
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[..., 0], rgb[..., 1] = (np.arange(width) % 256)[None, :], (np.arange(height) % 256)[:, None]
    return rgb


def ring_landmarks(cx=300.0, cy=400.0, rx=100.0, ry=130.0) -> np.ndarray:
    """478 landmarks on and inside an ellipse: their box is 2 rx by 2 ry around (cx, cy)."""
    angle = np.r_[np.linspace(0, 2 * np.pi, 120, endpoint=False), np.linspace(0, 20, 358)]
    radius = np.r_[np.ones(120), np.linspace(0.2, 0.9, 358)]
    return np.stack([cx + rx * radius * np.cos(angle), cy + ry * radius * np.sin(angle), np.zeros(478)], 1)


@pytest.mark.parametrize(("value", "on"), [("vggt", True), (" VGGT ", True), ("smirk", False), ("", False)])
def test_only_noseme_shape_vggt_asks_for_vggt_and_it_asks_for_smirk_too(monkeypatch, value, on):
    monkeypatch.setenv(vggt.ENV, value)
    assert vggt.wanted() is on
    assert smirk.wanted() is (on or value == "smirk")  # VGGT refines SMIRK's head


def test_without_the_variable_nothing_is_loaded_and_there_is_no_refined_head(monkeypatch):
    monkeypatch.setattr(vggt, "load", lambda: pytest.fail("VGGT was loaded without being asked for"))
    monkeypatch.setenv(vggt.ENV, "smirk")
    assert vggt.get_vggt() is None
    assert seam.vggt_head(np.zeros((5023, 3)), {"front": photo()}, ["front"], []) is None


def test_the_crop_is_the_square_of_2_2_times_the_longer_side_of_the_landmark_box_at_518_px():
    marks = ring_landmarks(rx=100, ry=130)  # a box of 200 x 260 around (300, 400): the square has 572 px
    crop, pixels = vggt.crop_face(photo(), marks)

    assert crop.shape == (518, 518, 3) and crop.dtype == np.uint8
    scale = 518 / (2.2 * 260)
    np.testing.assert_allclose(pixels, (marks[:, :2] - [300, 400]) * scale + 259, atol=1e-3)
    assert abs(int(crop[259, 259, 0]) - 300 % 256) <= 2 and abs(int(crop[259, 259, 1]) - 400 % 256) <= 2
    corner, _ = vggt.crop_face(photo(), ring_landmarks(100, 100, 60, 60))  # the square starts at (-32, -32)
    assert corner[0, 0].tolist() == [0, 0, 0] and corner[517, 517, 0] > 0  # black past the photo's edge


def test_the_points_are_the_confident_half_of_each_face_and_the_points_under_the_front_landmarks():
    world = np.random.default_rng(0).normal(size=(2, 518, 518, 3)).astype(np.float32)
    conf = np.broadcast_to(np.arange(518.0)[None, None, :], (2, 518, 518)).copy()  # trust grows to the right
    pixels = [ring_landmarks(259, 259, 100, 120)[:, :2], ring_landmarks(200, 259, 80, 120)[:, :2]]

    seen = vggt.face_points(world, conf, pixels)

    masks = [vggt.face_mask(px) for px in pixels]
    expected = sum(int((conf[v][masks[v]] >= np.median(conf[v][masks[v]])).sum()) for v in range(2))
    assert len(seen.points) == expected and seen.points.dtype == np.float64
    assert seen.points[:, 0].shape == (expected,)
    x = np.round(pixels[0][5]).astype(int)
    np.testing.assert_allclose(seen.landmarks[5], world[0, x[1], x[0]])
    assert seen.landmark_conf[5] == conf[0, x[1], x[0]]


def test_more_points_than_the_limit_are_cut_to_the_same_random_subset(monkeypatch):
    monkeypatch.setattr(vggt, "MAX_POINTS", 500)
    world = np.random.default_rng(1).normal(size=(1, 518, 518, 3)).astype(np.float32)
    conf = np.ones((1, 518, 518))
    pixels = [ring_landmarks(259, 259, 100, 120)[:, :2]]

    first, again = vggt.face_points(world, conf, pixels), vggt.face_points(world, conf, pixels)

    assert len(first.points) == 500
    np.testing.assert_array_equal(first.points, again.points)


def toy_flame(seed=0, n_landmarks=60):
    """A curved 20 x 20 grid of vertices 10 mm apart, 100 shape and 20 expression directions of a fraction of
    a millimetre, and landmarks inside random triangles of it."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(20.0) * 10 - 95, np.arange(20.0) * 10 - 95)
    base = np.stack([x.ravel(), y.ravel(), 0.004 * (x.ravel() ** 2 + y.ravel() ** 2)], 1)
    dirs = rng.normal(scale=0.03, size=(120, len(base), 3))
    corners = rng.integers(0, len(base), size=(n_landmarks, 3))
    bary = rng.dirichlet(np.ones(3), size=n_landmarks)
    landmark_dirs = (dirs[:, corners] * bary[None, :, :, None]).sum(2)
    ids = rng.choice(478, n_landmarks, replace=False)
    flame = vggt.FlameOffsets(
        torch.as_tensor(dirs),
        torch.as_tensor(landmark_dirs),
        torch.as_tensor(corners),
        torch.as_tensor(bary),
        ids,
        np.arange(len(base)),
    )
    return flame, base, rng


def seen_by_vggt(flame, head, rng, scale=0.004):
    """The head as VGGT would see it: turned, shifted and at its own scale; landmarks with full trust."""
    turn = Rotation.from_euler("xyz", [15, -25, 5], degrees=True).as_matrix()
    move = lambda p: scale * p @ turn.T + [0.1, -0.2, 0.9]  # noqa: E731
    marks = np.zeros((478, 3))
    corners, bary = flame.corners.numpy(), flame.bary.numpy()
    marks[flame.landmark_ids] = move((head[corners] * bary[..., None]).sum(1))
    conf = np.zeros(478, np.float32)
    conf[flame.landmark_ids] = 1.0
    return vggt.FacePoints(move(head)[rng.permutation(len(head))], marks, conf)


def test_the_offsets_bring_the_head_onto_the_points_and_the_expression_is_left_out(monkeypatch):
    monkeypatch.setattr(vggt, "PRIOR_SHAPE", 1e-6)  # a prior for FLAME's directions, not for these small ones
    monkeypatch.setattr(vggt, "PRIOR_EXPRESSION", 1e-6)
    flame, base, rng = toy_flame()
    shape, expression = rng.normal(size=100), rng.normal(size=20)
    dirs = flame.vertex_dirs.numpy()
    person = base + np.einsum("k,knc->nc", shape, dirs[:100])
    smiling = person + np.einsum("k,knc->nc", expression, dirs[100:])

    head = vggt.fit_offsets(seen_by_vggt(flame, smiling, rng), base, flame)

    assert head.shape == base.shape
    assert np.abs(person - base).max() > 0.5  # the person is not the base head ...
    np.testing.assert_allclose(head, person, atol=1e-4)  # ... and comes out exactly, neutral, in base's frame


def test_a_strong_prior_keeps_the_given_head(monkeypatch):
    monkeypatch.setattr(vggt, "PRIOR_SHAPE", 1e12)
    flame, base, rng = toy_flame(1)
    person = base + np.einsum("k,knc->nc", rng.normal(size=100), flame.vertex_dirs.numpy()[:100])

    head = vggt.fit_offsets(seen_by_vggt(flame, person, rng), base, flame)

    np.testing.assert_allclose(head, base, atol=1e-6)


def test_safetensors_are_read_without_the_library(tmp_path):
    tensors = {
        "a": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "b": torch.tensor([1.5, -2.25], dtype=torch.bfloat16),
        "c": torch.tensor([7, 8, 9]),
        "d": torch.tensor([0.5], dtype=torch.float16),
    }
    write_safetensors(tmp_path / "w.safetensors", tensors)

    read = vggt.read_safetensors(tmp_path / "w.safetensors")

    assert sorted(read) == ["a", "b", "c", "d"]
    for name, tensor in tensors.items():
        assert read[name].dtype == tensor.dtype and torch.equal(read[name], tensor)


def test_with_no_assets_vggt_is_unavailable_which_is_said_once_and_smirks_head_is_kept(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    monkeypatch.setenv(vggt.ENV, "vggt")

    with caplog.at_level(logging.WARNING):
        answers = [vggt.get_vggt(), vggt.get_vggt()]
        head = seam.vggt_head(np.zeros((5023, 3)), {"front": photo()}, ["front"], [None])
        seam.warm_smirk()  # the warmup does not fail either (SMIRK is absent too)

    assert answers == [None, None] and head is None
    said = [r.getMessage() for r in caplog.records if "VGGT" in r.getMessage()]
    assert len(said) == 1 and "model.safetensors is absent" in said[0] and "SMIRK's head" in said[0]


def test_load_names_what_is_absent_the_weights_then_the_code_then_einops(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "einops", None)  # "import einops" now raises ImportError
    with pytest.raises(vggt.VggtUnavailable, match="model.safetensors is absent"):
        vggt.load("cpu", tmp_path)
    (tmp_path / "vggt" / "weights").mkdir(parents=True)
    (tmp_path / vggt.WEIGHTS).write_bytes(b"")
    with pytest.raises(vggt.VggtUnavailable, match="holds no VGGT code"):
        vggt.load("cpu", tmp_path)
    (tmp_path / vggt.REPO / "vggt" / "models").mkdir(parents=True)
    (tmp_path / vggt.REPO / "vggt" / "models" / "vggt.py").write_text("")
    with pytest.raises(vggt.VggtUnavailable, match="einops is not installed"):
        vggt.load("cpu", tmp_path)


def test_without_a_gpu_vggt_is_not_loaded(vggt_assets, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(vggt.VggtUnavailable, match="CUDA GPU"):
        vggt.load(assets=vggt_assets)


def test_vggt_loads_from_the_assets_with_a_stand_in_for_the_hub_that_is_gone_afterwards(vggt_assets):
    before = sys.modules.get("huggingface_hub")

    model = vggt.load("cpu", vggt_assets)

    assert sys.modules.get("huggingface_hub") is before  # the stand-in served the import only
    assert str(vggt_assets / vggt.REPO) in sys.path
    assert model.network.aggregator.weight.dtype == torch.bfloat16  # the transformer in bfloat16
    assert model.network.point_head.weight.dtype == torch.float32
    torch.testing.assert_close(model.network.point_head.weight, torch.eye(3) * 0.01)
    np.testing.assert_array_equal(model.face, np.arange(10))
    seen = model.see([(photo(), ring_landmarks())] * 3)
    assert seen.points.shape[1] == 3 and len(seen.points) > 1000 and seen.seconds >= 0
    np.testing.assert_allclose(seen.points[:, 2], 0.01, rtol=1e-2)  # z = 1 under every pixel, at 0.01


def test_vggt_failing_on_these_photos_keeps_smirks_head(monkeypatch, caplog):
    class Broken:
        def refine(self, head_mm, photos, fitter):
            raise RuntimeError("out of memory")

    monkeypatch.setenv(vggt.ENV, "vggt")
    monkeypatch.setattr(vggt, "_LOADED", {"vggt": Broken()})
    monkeypatch.setattr("noseme_ml.fit.Fitter.load", lambda: None)

    with caplog.at_level(logging.WARNING):
        assert seam.vggt_head(np.zeros((5023, 3)), {"front": photo()}, ["front"], [None]) is None
    assert "VGGT failed on these photos" in caplog.records[-1].getMessage()


def test_vggt_sees_the_front_first_then_the_45s_that_are_there(monkeypatch):
    got = []

    class Seeing:
        def refine(self, head_mm, photos, fitter):
            got.extend(photos)
            return head_mm + 1.0

    class Seen:
        def __init__(self, name):
            self.landmarks_px = name

    monkeypatch.setenv(vggt.ENV, "vggt")
    monkeypatch.setattr(vggt, "_LOADED", {"vggt": Seeing()})
    monkeypatch.setattr("noseme_ml.fit.Fitter.load", lambda: None)
    views = ["left45", "right90", "front"]
    images = {v: v for v in views}

    head = seam.vggt_head(np.zeros((3, 3)), images, views, [Seen(v) for v in views])

    assert got == [("front", "front"), ("left45", "left45")] and head.tolist() == [[1.0] * 3] * 3


def test_the_centre_is_smirks_head_of_its_mean_shape_over_the_photos_vggt_sees(monkeypatch, caplog):
    centres = []

    class Seeing:
        def refine(self, head_mm, photos, fitter):
            centres.append(head_mm)
            return head_mm

    class Seen:
        def __init__(self, name):
            self.landmarks_px = name

    def shape(rgb, landmarks_px):
        if rgb == "left45":
            raise RuntimeError("no face")
        return np.full(300, {"front": 1.0, "right45": 3.0}[rgb])

    model = smirk.SmirkShape(None, np.zeros((2, 3)), np.ones((6, 300)) / 300)
    monkeypatch.setattr(model, "shape", shape)
    monkeypatch.setenv(vggt.ENV, "vggt")
    monkeypatch.setattr(vggt, "_LOADED", {"vggt": Seeing()})
    monkeypatch.setattr(smirk, "_LOADED", {"smirk": model})
    monkeypatch.setattr("noseme_ml.fit.Fitter.load", lambda: None)
    front_head = np.full((2, 3), 7.0)

    with caplog.at_level(logging.WARNING):
        seam.vggt_head(front_head, {v: v for v in VIEWS3}, list(VIEWS3), [Seen(v) for v in VIEWS3])
        seam.vggt_head(front_head, {"front": "front"}, ["front"], [Seen("front")])

    np.testing.assert_allclose(centres[0], np.full((2, 3), 2.0))  # the mean of 1 and 3; left45 left out
    assert centres[1] is front_head  # the front photo alone: its head as it was
    assert "left out of the mean" in caplog.records[0].getMessage()


VIEWS3 = ("front", "right45", "left45")


def capped_sphere():
    """A 50 mm sphere whose cap facing +z (z > 35 mm) stands for the nose mask, and a denser sphere's
    vertices on that cap as the points."""
    import trimesh

    head = trimesh.creation.icosphere(subdivisions=3, radius=50.0)
    dense = trimesh.creation.icosphere(subdivisions=5, radius=1.0).vertices
    nose = np.flatnonzero(head.vertices[:, 2] > 35.0)
    cap = dense[dense[:, 2] > 0.8]
    return np.asarray(head.vertices), np.asarray(head.faces), nose, cap


def test_points_on_the_head_leave_it_as_it_is():
    head, faces, nose, cap = capped_sphere()
    np.testing.assert_allclose(vggt.refine_nose(head, head[nose], faces, nose), head, atol=1e-9)
    curved = vggt.refine_nose(
        head, cap * 50.0, faces, nose
    )  # the sphere between the vertices: below their planes
    assert np.abs(np.linalg.norm(curved, axis=1) - 50.0).max() < 0.1


def test_the_nose_follows_points_above_it_along_its_normals_and_nothing_else_moves(monkeypatch):
    monkeypatch.setattr(vggt, "NOSE_SMOOTH", 1.0)
    head, faces, nose, cap = capped_sphere()

    out = vggt.refine_nose(head, cap * 51.5, faces, nose)  # 1.5 mm above the cap

    moved = np.linalg.norm(out, axis=1) - 50.0
    others = np.setdiff1d(np.arange(len(head)), nose)
    np.testing.assert_allclose(out[others], head[others])
    core = nose[head[nose, 2] > 48.0]
    assert np.all(moved[core] > 1.2) and np.all(
        moved[core] < 1.55
    )  # out along the normal, nearly all the way
    edge = nose[head[nose, 2] < 38.0]
    assert moved[edge].max() < moved[core].min()  # faded toward the mask's edge: no step there
    step = out[core] - head[core]
    cosine = np.sum(step * head[core], 1) / np.linalg.norm(step, axis=1) / np.linalg.norm(head[core], axis=1)
    assert cosine.min() > 0.999  # along the vertex normals, which on this sphere are nearly radial


def test_the_nose_moves_at_most_the_clamp_and_far_points_are_not_its_own(monkeypatch):
    head, faces, nose, cap = capped_sphere()
    monkeypatch.setattr(vggt, "NOSE_ROBUST_MM", 100.0)  # no down-weighting: the clamp is what holds
    monkeypatch.setattr(vggt, "NOSE_NEAR_MM", 4.5)

    out = vggt.refine_nose(head, cap * 54.0, faces, nose)  # 4 mm above

    assert np.linalg.norm(out, axis=1).max() - 50.0 == pytest.approx(vggt.NOSE_MAX_MM)
    far = vggt.refine_nose(head, cap * 60.0, faces, nose)  # 10 mm away: nothing to follow
    np.testing.assert_allclose(far, head)


def test_the_nose_refinement_is_off_unless_asked_for(monkeypatch):
    assert vggt.nose_wanted() is False
    monkeypatch.setenv(vggt.NOSE_ENV, "1")
    assert vggt.nose_wanted() is True


@pytest.mark.assets
@pytest.mark.gpu
def test_the_real_vggt_refines_smirks_head_for_a_dev_photo_set():
    """Needs VGGT, SMIRK and one of the team's dev photo sets (``NOSEME_DEV_PHOTOS``, default ``data/dev``
    next to the assets folder). Nothing of the photos is printed or stored."""
    from noseme_ml.fit import Fitter
    from noseme_ml.io import load_image
    from noseme_ml.landmarks import get_detector

    root = assets_dir()
    folder = Path(os.environ.get("NOSEME_DEV_PHOTOS") or root.parent / "data" / "dev") / "p01"
    if not torch.cuda.is_available() or not (folder / "front.jpg").is_file():
        pytest.skip("needs a GPU and data/dev/p01")
    try:
        head_model, model = smirk.load(), vggt.load()
    except (smirk.SmirkUnavailable, vggt.VggtUnavailable) as error:
        pytest.skip(str(error))
    photos = []
    for name in vggt.VIEWS:
        image = load_image(folder / f"{name}.jpg")
        found = get_detector().detect(image.rgb, max_side=1024)
        assert found.found
        photos.append((image.rgb, found.landmarks))
    head = head_model.head(*photos[0])[1]

    refined = model.refine(head, photos, Fitter.load())

    assert refined.shape == head.shape and np.isfinite(refined).all()
    from noseme_ml.fit.fitter import _moved_onto

    moved = np.linalg.norm(
        refined - _moved_onto(head, Fitter.load().model.flame.template.cpu().numpy()), axis=1
    )
    assert 0.2 < moved.mean() < 6.0  # SMIRK's head, changed by a few millimetres, not a monster
