"""The dense embedding on the real FLAME template and the real MediaPipe mesh. Run locally, needs assets/."""

import numpy as np
import pytest

from noseme_ml.doctor import assets_dir
from noseme_ml.embedding import Embedding, build_dense_embedding, cross_validate, surface_triangles
from noseme_ml.flame import load_masks, read_obj

FLAME = assets_dir() / "flame"
CANONICAL = assets_dir() / "mediapipe" / "canonical_face_model.obj"
NEEDED = [
    FLAME / "head_template.obj",
    FLAME / "FLAME_masks.pkl",
    FLAME / "mediapipe_landmark_embedding.npz",
    CANONICAL,
]

pytestmark = pytest.mark.assets


@pytest.fixture(scope="module")
def real():
    if not all(p.exists() for p in NEEDED):
        pytest.skip("run scripts/fetch_assets.sh first")
    vertices, faces = read_obj(FLAME / "head_template.obj")
    vertices = vertices - vertices.mean(0)
    canonical, _ = read_obj(CANONICAL)
    masks = load_masks(FLAME / "FLAME_masks.pkl")
    seed = Embedding.load(FLAME / "mediapipe_landmark_embedding.npz")
    triangles = surface_triangles(faces, masks)
    dense, _ = build_dense_embedding(canonical, vertices, faces, seed, triangles)
    return vertices, faces, masks, seed, triangles, canonical, dense


def test_held_out_seed_points_land_within_a_few_millimeters_on_the_real_template(real):
    vertices, faces, _, seed, triangles, canonical, _ = real
    errors = cross_validate(canonical, vertices, faces, seed, triangles)
    assert errors.mean() < 1.5
    assert errors.max() < 5.0


def test_dense_embedding_reproduces_the_105_given_points(real):
    vertices, faces, _, seed, _, _, dense = real
    ours = dense.points(vertices, faces)[seed.landmark_indices]
    assert np.linalg.norm(ours - seed.points(vertices, faces), axis=1).max() * 1000 < 1.0


def test_dense_embedding_puts_the_face_parts_in_their_flame_regions(real):
    vertices, faces, masks, _, _, _, dense = real
    nearest = faces[dense.face_idx][np.arange(len(dense.face_idx)), dense.bary.argmax(1)]

    def in_region(name, ids):
        return np.isin(nearest[ids], masks[name]).all()

    assert in_region("lips", [61, 291, 0, 13, 14, 17, 78, 308])  # mouth corners, lip centers
    assert in_region("eye_region", [33, 133, 263, 362, 159, 145, 386, 374])  # eye corners and lids
    assert in_region("nose", [4, 5, 195, 197])  # tip and bridge
    assert in_region("forehead", [10, 151, 9, 108, 337])
    points = dense.points(vertices, faces)
    assert points[:, 1].argmin() == 152  # MediaPipe chin is the lowest point, 10 the highest
    assert points[:, 1].argmax() == 10


def test_mediapipe_nose_tip_lands_on_the_most_forward_flame_nose_vertex(real):
    vertices, faces, masks, _, _, _, dense = real
    nose = masks["nose"]
    pronasale = vertices[nose[vertices[nose, 2].argmax()]]  # most forward vertex of the nose
    tip = dense.points(vertices, faces)[4]  # canonical vertex 4 is the most forward of the MediaPipe mesh
    assert np.linalg.norm(tip - pronasale) * 1000 < 2.0


def test_generated_asset_has_one_valid_row_per_mediapipe_point(real):
    path = FLAME / "mediapipe_dense_embedding.npz"
    if not path.exists():
        pytest.skip("run scripts/build_mediapipe_embedding.py first")
    _, faces, _, _, triangles, _, _ = real
    saved = Embedding.load(path)
    assert saved.landmark_indices.tolist() == list(range(468))
    assert np.isin(saved.face_idx, triangles).all()  # every point sits on a face-region triangle
    assert (saved.bary >= -1e-9).all()
    np.testing.assert_allclose(saved.bary.sum(1), 1.0)
