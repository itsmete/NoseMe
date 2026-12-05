"""The proof: random FLAME identities, synthetic cameras, noisy landmarks, millimeters against the mean head.

Needs the GPU and the real files (``assets/flame``). Run it locally before a handoff; CI skips it. The photos
are synthetic: landmarks are FLAME surface points seen through pinhole cameras with pixel noise, so these
numbers show that the fitter works and how fast, not what MediaPipe errors on real faces will cost.
"""

import numpy as np
import pytest
import torch

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding import Embedding, EmbeddingLayer
from noseme_ml.eval import NoseLandmarks, alar_base_width, tip_projection
from noseme_ml.fit import LandmarkFlame
from noseme_ml.fit.camera import focal_px
from noseme_ml.fit.evaluate import benchmark, head_in_frame
from noseme_ml.fit.init import azimuth_of
from noseme_ml.fit.scale import iris_scale
from noseme_ml.fit.synthetic import render_scene
from noseme_ml.flame import Flame, load_flame, load_masks

pytestmark = [pytest.mark.gpu, pytest.mark.assets]
FLAME = assets_dir() / "flame"


@pytest.fixture(scope="module")
def head():
    needed = [
        FLAME / "flame2023_Open.pkl",
        FLAME / "mediapipe_dense_embedding.npz",
        FLAME / "FLAME_masks.pkl",
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("needs flame2023_Open.pkl, the dense embedding and the masks in assets/flame")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    flame = Flame(load_flame(needed[0])).to("cuda")
    emb = Embedding.load(needed[1])
    layer = EmbeddingLayer(emb, flame.faces.cpu().numpy()).to("cuda")
    yield LandmarkFlame(flame, layer), emb.landmark_indices, load_masks(needed[2])
    torch.cuda.empty_cache()


def test_five_views_beat_the_mean_head_by_a_wide_margin_in_millimeters_in_under_20_seconds(head):
    result = benchmark(*head, n_heads=8, noise_px=1.5, n_shape=300)
    print("\n" + result.table())
    for align in ("rigid", "none"):
        for name in ("face", "nose", "pronasale", "tip_projection", "alar_base_width"):
            assert result.fit[align][name].mean < 0.5 * result.mean_head[align][name].mean, (align, name)
    assert result.fit["rigid"]["nose"].p95 < 1.5  # mm, against about 6 for the mean head
    assert result.seconds.max() < 20.0  # about 0.25 s on the RTX 5080


def test_the_three_required_views_alone_still_beat_the_mean_head(head):
    result = benchmark(*head, n_heads=8, noise_px=1.5, n_shape=300, azimuths=(0.0, -45.0, 45.0))
    print("\n" + result.table())
    assert result.fit["rigid"]["nose"].mean < 0.5 * result.mean_head["rigid"]["nose"].mean


def test_landmarks_that_disagree_with_the_embedding_by_1_5_mm_still_beat_the_mean_head(head):
    result = benchmark(*head, n_heads=8, noise_px=1.5, n_shape=300, bias_mm=1.5)
    print("\n" + result.table())
    assert result.fit["rigid"]["face"].mean < 0.7 * result.mean_head["rigid"]["face"].mean
    assert result.fit["rigid"]["nose"].mean < 0.7 * result.mean_head["rigid"]["nose"].mean


def test_a_head_6_percent_bigger_than_the_average_is_closer_to_the_truth_than_the_mean_head(head):
    result = benchmark(*head, n_heads=8, noise_px=1.5, n_shape=300, size=1.06)
    print("\n" + result.table())
    assert (
        result.fit["none"]["face"].mean < result.mean_head["none"]["face"].mean
    )  # the iris pulls toward 1.06


def test_the_mean_head_has_the_nose_numbers_the_vertex_table_was_picked_for(head):
    model, ids, _ = head
    zero = (
        torch.zeros(300, dtype=model.dtype, device="cuda"),
        torch.zeros(100, dtype=model.dtype, device="cuda"),
    )
    mean = head_in_frame(model, ids, *zero)
    nose = NoseLandmarks.from_table()
    assert tip_projection(mean, nose) == pytest.approx(26.6, abs=0.5)  # mm, from the table's own check on #78
    assert alar_base_width(mean, nose) == pytest.approx(30.5, abs=0.5)


def test_the_iris_reads_one_on_the_true_head_and_cameras(head):
    """The scene and the estimator agree on where the iris is. What the fit gets wrong is the head's size."""
    model, ids, masks = head
    eyeballs = {"left": masks["left_eyeball"], "right": masks["right_eyeball"]}
    scene = render_scene(model, eyeballs, np.random.default_rng(3), n_shape=50, noise_px=0.0)
    centers = {side: scene.vertices[idx].mean(0) for side, idx in eyeballs.items()}
    radius = np.mean(
        [np.linalg.norm(scene.vertices[eyeballs[s]] - centers[s], axis=1).mean() for s in centers]
    )
    focal = np.array([focal_px(26.0, *v.image_size) for v in scene.views])
    azimuth = np.array([azimuth_of(r, t) for r, t in zip(scene.rotation, scene.translation, strict=True)])
    iris = iris_scale(
        [v.landmarks_px for v in scene.views],
        focal,
        scene.rotation,
        scene.translation,
        azimuth,
        centers,
        radius,
    )
    assert iris.n_eyes >= 4 and iris.factor == pytest.approx(1.0, abs=0.003)
