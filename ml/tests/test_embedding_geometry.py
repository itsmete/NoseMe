"""Geometry helpers and the landmark embedding file and layer, against hand-worked answers."""

import numpy as np
import pytest
import torch

from noseme_ml.embedding import Embedding, EmbeddingLayer
from noseme_ml.embedding.geometry import closest_points_on_triangles, similarity_transform

TRI = np.array([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]])


@pytest.mark.parametrize(
    ("point", "bary", "distance"),
    [
        ((0.25, 0.25, 1.0), (0.5, 0.25, 0.25), 1.0),  # above the inside: straight down
        ((-1.0, -1.0, 0.5), (1.0, 0.0, 0.0), 1.5),  # beyond vertex a: sqrt(1 + 1 + 0.25)
        ((0.5, -1.0, 0.0), (0.5, 0.5, 0.0), 1.0),  # beside edge ab
        ((2.0, 2.0, 0.0), (0.0, 0.5, 0.5), 1.5 * 2**0.5),  # beside edge bc: nearest is (0.5, 0.5)
        ((-1.0, 0.25, 0.0), (0.75, 0.0, 0.25), 1.0),  # beside edge ac
        ((3.0, -1.0, 0.0), (0.0, 1.0, 0.0), 5**0.5),  # beyond vertex b: sqrt(2^2 + 1)
    ],
)
def test_closest_point_on_one_triangle(point, bary, distance):
    tri, got_bary, got_dist = closest_points_on_triangles(np.array([point]), TRI)
    assert tri[0] == 0
    np.testing.assert_allclose(got_bary[0], bary, atol=1e-12)
    np.testing.assert_allclose(got_dist[0], distance, atol=1e-12)


def test_closest_point_picks_the_nearer_of_two_triangles():
    far = TRI + np.array([0.0, 0.0, 5.0])
    points = np.array([[0.2, 0.2, 4.0], [0.2, 0.2, 0.5]])
    tri, _, dist = closest_points_on_triangles(points, np.concatenate([TRI, far]))
    assert tri.tolist() == [1, 0]
    np.testing.assert_allclose(dist, [1.0, 0.5])


def test_closest_point_agrees_with_a_dense_sampling_of_the_triangle():
    rng = np.random.default_rng(5)
    tri = rng.normal(size=(1, 3, 3))
    points = rng.normal(size=(20, 3)) * 2
    u, v = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 300))
    keep = u + v <= 1
    weights = np.stack([u[keep], v[keep], (1 - u - v)[keep]], -1)  # (S, 3)
    brute = np.linalg.norm(points[:, None] - (weights @ tri[0])[None], axis=-1).min(1)

    _, _, dist = closest_points_on_triangles(points, tri)

    assert np.all(dist <= brute + 1e-12)  # the exact answer is never worse than the sampled one
    np.testing.assert_allclose(dist, brute, atol=5e-3)


def test_similarity_recovers_scale_rotation_and_shift_and_never_mirrors():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(30, 3))
    angle = 0.7
    rot = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    dst = 0.01 * src @ rot.T + np.array([1.0, 2.0, 3.0])

    scale, got_rot, trans = similarity_transform(src, dst)

    assert scale == pytest.approx(0.01)
    np.testing.assert_allclose(got_rot, rot, atol=1e-12)
    np.testing.assert_allclose(trans, [1, 2, 3], atol=1e-12)
    mirrored = similarity_transform(src, dst * np.array([-1, 1, 1]))
    assert np.linalg.det(mirrored[1]) == pytest.approx(1.0)


def test_embedding_file_round_trips_with_the_smirk_key_names(tmp_path):
    emb = Embedding(np.array([4, 9]), np.array([12, 3]), np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]]))
    emb.save(tmp_path / "e.npz", source="test")

    back = Embedding.load(tmp_path / "e.npz")

    assert set(np.load(tmp_path / "e.npz").files) >= {"landmark_indices", "lmk_face_idx", "lmk_b_coords"}
    np.testing.assert_array_equal(back.landmark_indices, emb.landmark_indices)
    np.testing.assert_array_equal(back.face_idx, emb.face_idx)
    np.testing.assert_allclose(back.bary, emb.bary)


def test_layer_gives_the_barycentric_mix_of_the_corner_values_for_every_batch_item():
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    emb = Embedding(np.array([7, 8]), np.array([0, 1]), np.array([[0.5, 0.25, 0.25], [0.0, 0.5, 0.5]]))
    ones = [[1.0, 1, 1]] * 4
    verts = torch.tensor([[[0.0, 0, 0], [4, 0, 0], [0, 8, 0], [0, 0, 12]], ones])

    got = EmbeddingLayer(emb, faces)(verts)

    # item 0: 0.5*(0,0,0) + 0.25*(4,0,0) + 0.25*(0,8,0), and 0.5*(0,8,0) + 0.5*(0,0,12); item 1 is all ones
    torch.testing.assert_close(got[0], torch.tensor([[1.0, 2.0, 0.0], [0.0, 4.0, 6.0]]))
    torch.testing.assert_close(got[1], torch.ones(2, 3))
