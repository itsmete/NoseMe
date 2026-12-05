"""The registration on a synthetic head where the true answer is known."""

import numpy as np
import pytest
import trimesh

from noseme_ml.embedding import Embedding, build_dense_embedding, cross_validate, surface_triangles


def synthetic_case(n_points=300, n_seed=70):
    """A head-sized template and a 'canonical' mesh with points at known places on it, bent and scaled."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.09)
    vertices = np.asarray(sphere.vertices) * np.array([1.0, 1.2, 1.0])
    faces = np.asarray(sphere.faces)
    rng = np.random.default_rng(7)
    face_idx = rng.integers(len(faces), size=n_points)
    bary = rng.dirichlet(np.ones(3), size=n_points)
    truth = (vertices[faces[face_idx]] * bary[:, :, None]).sum(1)
    bent = truth + 0.003 * np.sin(truth[:, [1, 2, 0]] * 30.0)  # a smooth 3 mm wave the registration must undo
    angle = 0.4
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    canonical = (bent @ rot.T) * 100.0 + np.array([0.0, 3.0, -1.0])  # meters to centimeters, moved and turned
    seed = Embedding(np.arange(n_seed), face_idx[:n_seed], bary[:n_seed])
    return vertices, faces, canonical, seed, truth


def test_registration_puts_unseen_points_back_within_a_millimeter_on_a_synthetic_head():
    vertices, faces, canonical, seed, truth = synthetic_case()

    dense, _ = build_dense_embedding(canonical, vertices, faces, seed, np.arange(len(faces)))

    err = np.linalg.norm(dense.points(vertices, faces) - truth, axis=1)[len(seed.landmark_indices) :] * 1000
    assert err.mean() < 1.0
    assert np.percentile(err, 95) < 2.0


def test_held_out_seed_points_are_reported_with_the_same_small_error():
    vertices, faces, canonical, seed, _ = synthetic_case()

    errors = cross_validate(canonical, vertices, faces, seed, np.arange(len(faces)))

    assert errors.shape == (70,)
    assert errors.mean() < 1.0


def test_template_in_millimeters_is_refused():
    vertices, faces, canonical, seed, _ = synthetic_case()
    with pytest.raises(ValueError, match="meters"):
        build_dense_embedding(canonical, vertices * 1000, faces, seed, np.arange(len(faces)))


def test_surface_triangles_keep_only_triangles_fully_inside_the_regions():
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    none = np.array([], dtype=np.int64)
    masks = {
        "face": np.array([0, 1, 2, 3]),
        "nose": np.array([2]),
        "eye_region": none,
        "lips": none,
        "forehead": none,
    }
    assert surface_triangles(faces, masks).tolist() == [0, 1]
