"""The SMIRK face shape with stand-ins: the switch, the crop, the fallback when it is absent, the loading.

No test here needs the SMIRK weights, FLAME 2020 or timm, except the one marked ``assets``.
"""

import importlib.util
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_flame_io import tiny_flame_dict

from noseme_ml.doctor import assets_dir
from noseme_ml.fit import smirk
from noseme_ml.pipeline import fit as seam

FAKE_TIMM = """
import torch

class Backbone(torch.nn.Module):
    feature_info = [{"num_chs": 3}, {"num_chs": 4}]

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 1)

    def forward(self, image):
        return [image, self.conv(image)]

def create_model(name, pretrained=True, features_only=False):
    assert name == "tf_mobilenetv3_large_minimal_100" and pretrained is False and features_only is True
    return Backbone()
"""


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Every test starts with nothing loaded, the shape ``fit`` (conftest), and leaves ``sys.path`` and timm
    as they were."""
    monkeypatch.setattr(smirk, "_LOADED", {})
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "timm", raising=False)


@pytest.fixture
def no_timm(monkeypatch):
    monkeypatch.setitem(sys.modules, "timm", None)  # "import timm" now raises ImportError


@pytest.fixture
def smirk_assets(tmp_path, monkeypatch) -> Path:
    """An assets folder with a stand-in for everything SMIRK needs: a 6-vertex "FLAME 2020", a timm in
    ``smirk/pylib`` whose backbone is one small layer, and a checkpoint for it."""
    if importlib.util.find_spec("timm") is not None:
        pytest.skip("timm is installed, so the pylib folder is never read")
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    rng = np.random.default_rng(0)
    flame = tiny_flame_dict(rng) | {"shapedirs": rng.normal(size=(6, 3, 400)), "extra": {1, 2}}
    (tmp_path / "flame" / "FLAME2020").mkdir(parents=True)
    (tmp_path / smirk.FLAME_2020).write_bytes(pickle.dumps(flame, protocol=2))
    (tmp_path / smirk.PYLIB / "timm").mkdir(parents=True)
    (tmp_path / smirk.PYLIB / "timm" / "__init__.py").write_text(FAKE_TIMM)
    generator = torch.Generator().manual_seed(0)
    checkpoint = {
        "smirk_encoder.shape_encoder.encoder.conv.weight": torch.randn(4, 3, 1, 1, generator=generator),
        "smirk_encoder.shape_encoder.encoder.conv.bias": torch.randn(4, generator=generator),
        "smirk_encoder.shape_encoder.shape_layers.0.weight": torch.randn(300, 4, generator=generator),
        "smirk_encoder.shape_encoder.shape_layers.0.bias": torch.randn(300, generator=generator),
        "smirk_encoder.pose_encoder.pose_cam_layers.0.bias": torch.zeros(6),  # not read
        "smirk_generator.weight": torch.zeros(2),  # not read
    }
    (tmp_path / "smirk" / "weights").mkdir()
    torch.save(checkpoint, tmp_path / smirk.WEIGHTS)
    return tmp_path


def photo(width=400, height=300) -> np.ndarray:
    """Red holds the column and green the row of each pixel, so a crop shows where it came from."""
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[..., 0], rgb[..., 1] = np.arange(width)[None, :], np.arange(height)[:, None]
    return rgb


def box_landmarks(left, top, right, bottom) -> np.ndarray:
    points = np.full((478, 3), [(left + right) / 2, (top + bottom) / 2, 0.0], np.float32)
    points[0, :2], points[1, :2] = (left, top), (right, bottom)
    return points


@pytest.mark.parametrize(
    ("value", "on"), [("smirk", True), (" SMIRK ", True), ("vggt", True), ("fit", False), ("other", False)]
)
def test_noseme_shape_smirk_or_vggt_asks_for_smirk(monkeypatch, value, on):
    monkeypatch.setenv(smirk.ENV, value)
    assert smirk.wanted() is on


def test_with_noseme_shape_fit_the_landmark_fit_is_used_and_nothing_is_loaded(monkeypatch):
    monkeypatch.setattr(smirk, "load", lambda: pytest.fail("SMIRK was loaded without being asked for"))
    assert smirk.wanted() is False and smirk.get_smirk() is None
    assert seam.smirk_head(photo(), box_landmarks(100, 100, 200, 200)) is None


def test_the_crop_is_the_square_of_1_4_times_the_landmark_box_at_224_px():
    # A 100 x 60 box around (150, 130): its size is the mean of both sides, 80, so the square has 112 px.
    crop = smirk.crop_face(photo(), box_landmarks(100, 100, 200, 160))

    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8
    assert crop[0, 0, :2].tolist() == [94, 74]  # the corner: the center minus half of 112
    assert crop[223, 223, :2].tolist() == [206, 186]
    assert abs(int(crop[112, 112, 0]) - 150) <= 1 and abs(int(crop[112, 112, 1]) - 130) <= 1


def test_a_crop_that_reaches_past_the_photo_is_black_there():
    crop = smirk.crop_face(photo(), box_landmarks(0, 0, 100, 100))  # the square starts at (-20, -20)
    assert crop[0, 0].tolist() == [0, 0, 0] and crop[223, 223, 0] > 0


def test_the_encoder_sees_the_crop_as_rgb_in_0_to_1_and_the_head_is_template_plus_shape():
    seen = []

    def encoder(image):
        seen.append(image)
        return torch.arange(300.0)[None] / 300

    rng = np.random.default_rng(0)
    model = smirk.SmirkShape(encoder, rng.normal(size=(6, 3)), rng.normal(size=(18, 300)))

    shape, head = model.head(photo(), box_landmarks(100, 100, 200, 160))

    assert seen[0].shape == (1, 3, 224, 224) and seen[0].dtype == torch.float32
    assert seen[0].min() >= 0 and seen[0].max() <= 1 and seen[0][0, 0, 0, 0] == pytest.approx(94 / 255)
    np.testing.assert_allclose(shape, np.arange(300) / 300, atol=1e-6)
    np.testing.assert_allclose(head, model.template_mm + (model.shape_dirs_mm @ shape).reshape(6, 3))


def test_with_no_assets_smirk_is_unavailable_which_is_said_once_and_the_fit_goes_on(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    monkeypatch.setenv(smirk.ENV, "smirk")

    with caplog.at_level(logging.WARNING):
        answers = [smirk.get_smirk(), smirk.get_smirk()]
        head = seam.smirk_head(photo(), box_landmarks(100, 100, 200, 200))
        seam.warm_smirk()  # the warmup does not fail either

    assert answers == [None, None] and head is None
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "SMIRK_em1.pt is absent" in said[0] and "landmark fit" in said[0]


def test_load_names_what_is_absent_the_weights_then_flame_2020_then_timm(tmp_path, no_timm):
    with pytest.raises(smirk.SmirkUnavailable, match="SMIRK_em1.pt is absent"):
        smirk.load("cpu", tmp_path)
    (tmp_path / "smirk" / "weights").mkdir(parents=True)
    (tmp_path / smirk.WEIGHTS).write_bytes(b"")
    with pytest.raises(smirk.SmirkUnavailable, match="generic_model.pkl is absent"):
        smirk.load("cpu", tmp_path)
    (tmp_path / "flame" / "FLAME2020").mkdir(parents=True)
    (tmp_path / smirk.FLAME_2020).write_bytes(b"")
    with pytest.raises(smirk.SmirkUnavailable, match="timm is not installed"):
        smirk.load("cpu", tmp_path)
    assert str(tmp_path / smirk.PYLIB) not in sys.path  # no such folder: the path is left alone


def test_smirk_loads_from_the_assets_with_timm_read_from_the_pylib_folder(smirk_assets, monkeypatch, caplog):
    monkeypatch.setenv(smirk.ENV, "smirk")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with caplog.at_level(logging.WARNING):
        model = smirk.get_smirk()

    assert model is not None and smirk.get_smirk() is model  # loaded once
    assert sys.path[-1] == str(smirk_assets / smirk.PYLIB)  # added last, and said
    assert [r.getMessage() for r in caplog.records] == [
        f"SMIRK: timm is not installed, reading it from {smirk_assets / smirk.PYLIB}"
    ]
    assert model.template_mm.shape == (6, 3) and model.shape_dirs_mm.shape == (18, 300)
    shape, head = model.head(photo(), box_landmarks(100, 100, 200, 160))
    assert shape.shape == (300,) and np.isfinite(shape).all() and np.abs(shape).max() > 0
    np.testing.assert_allclose(head, model.vertices(shape))
    np.testing.assert_allclose(seam.smirk_head(photo(), box_landmarks(100, 100, 200, 160)), head)


def test_a_checkpoint_of_another_network_makes_smirk_unavailable_not_the_pipeline_fail(
    smirk_assets, monkeypatch, caplog
):
    torch.save({"something.else": torch.zeros(1)}, smirk_assets / smirk.WEIGHTS)
    monkeypatch.setenv(smirk.ENV, "smirk")

    with caplog.at_level(logging.WARNING):
        assert smirk.get_smirk() is None
    assert "holds no SMIRK shape encoder" in caplog.records[-1].getMessage()


def test_smirk_failing_on_one_photo_gives_that_photo_to_the_landmark_fit(monkeypatch, caplog):
    def broken(image):
        raise RuntimeError("out of memory")

    monkeypatch.setenv(smirk.ENV, "smirk")
    monkeypatch.setattr(
        smirk, "_LOADED", {"smirk": smirk.SmirkShape(broken, np.zeros((6, 3)), np.zeros((18, 300)))}
    )

    with caplog.at_level(logging.WARNING):
        assert seam.smirk_head(photo(), box_landmarks(100, 100, 200, 160)) is None
    assert "SMIRK failed on this photo" in caplog.records[-1].getMessage()


@pytest.mark.assets
def test_the_real_smirk_gives_a_plausible_head_for_a_dev_photo_and_the_fit_keeps_it():
    """Needs the SMIRK assets and one of the team's dev photo sets (``NOSEME_DEV_PHOTOS``, default
    ``data/dev`` next to the assets folder). Nothing of the photo is printed or stored."""
    from noseme_ml.fit import Fitter, ViewObservation
    from noseme_ml.io import load_image
    from noseme_ml.landmarks import get_detector

    root = assets_dir()
    folder = Path(os.environ.get("NOSEME_DEV_PHOTOS") or root.parent / "data" / "dev") / "p01"
    needed = [root / smirk.WEIGHTS, root / smirk.FLAME_2020, root / "flame" / "flame2023_Open.pkl"]
    if not all(p.is_file() for p in [*needed, folder / "front.jpg"]):
        pytest.skip("needs the SMIRK weights, FLAME 2020 and 2023, and data/dev/p01")
    try:
        model = smirk.load()
    except smirk.SmirkUnavailable as error:
        pytest.skip(str(error))
    views, front = [], None
    for name in ("front", "right45", "left45"):
        image = load_image(folder / f"{name}.jpg")
        found = get_detector().detect(image.rgb)
        assert found.found
        views.append(ViewObservation(found.landmarks, (image.width, image.height), image.focal_35mm))
        front = front if front is not None else (image.rgb, found.landmarks)

    shape, head = model.head(*front)
    fitter = Fitter.load_for_given_shape()
    result = fitter.fit_given(views, head)

    assert shape.shape == (300,) and np.isfinite(shape).all()
    offset = np.linalg.norm(head - model.template_mm, axis=1)
    assert 0.5 < offset.mean() < 15.0  # a person, not the mean head and not a monster (mm)
    assert not result.shape.any() and len(result.cameras) == 3
    assert result.rmse_px[0] < 0.02 * max(views[0].image_size)  # the front landmarks agree with the head
    # The head is SMIRK's up to the expression, the iris scale and the frame: the same size within the scale.
    size = np.linalg.norm(result.vertices_mm - result.vertices_mm.mean(0), axis=1).mean()
    assert size / result.scale == pytest.approx(np.linalg.norm(head - head.mean(0), axis=1).mean(), rel=0.02)
