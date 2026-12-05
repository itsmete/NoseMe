"""views.json, landmarks.json and tools.json against their schemas, with numbers worked out by hand."""

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from noseme_ml.doctor import assets_dir
from noseme_ml.export import UVMesh, expand_to_copies, write_json_files
from noseme_ml.export.documents import landmarks_doc, tools_doc, views_doc
from noseme_ml.export.vertices import LANDMARKS
from noseme_ml.fit.frame import DEFAULT_ANCHORS

CONTRACTS = Path(__file__).resolve().parents[2] / "shared" / "contracts"


def validate(name: str, doc: dict) -> None:
    schema = json.loads((CONTRACTS / f"{name}.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(doc)


@pytest.fixture
def numbered_mesh() -> UVMesh:
    """FLAME vertex v is split vertex 5022 - v, and vertex 3526 has a second copy at the end."""
    source = np.r_[np.arange(5023)[::-1], 3526]
    return UVMesh(faces=np.zeros((0, 3), dtype=np.int64), uv=np.zeros((5024, 2)), source=source)


@pytest.fixture
def numbered_vertices() -> np.ndarray:
    return np.arange(5023)[:, None] * np.array([0.1, 0.2, 0.3])  # vertex v is at (0.1 v, 0.2 v, 0.3 v) mm


def test_views_stand_900_mm_from_the_target_at_the_contract_azimuths():
    doc = views_doc(np.array([0.0, 10.0, 100.0]))

    validate("views", doc)
    by_id = {view["id"]: view for view in doc["views"]}
    # 900 sin 45 = 636.4; "below" is 50 degrees under the horizon: 900 sin 50 = 689.4, 900 cos 50 = 578.5
    assert by_id["front"]["position"] == [0, 10, 1000]
    assert by_id["right45"]["position"] == [-636.4, 10, 736.4]  # the person's right is -X
    assert by_id["left45"]["position"] == [636.4, 10, 736.4]
    assert by_id["right90"]["position"] == [-900, 10, 100]
    assert by_id["left90"]["position"] == [900, 10, 100]
    assert by_id["below"]["position"] == [0, -679.4, 678.5]
    assert {tuple(view["target"]) for view in doc["views"]} == {(0, 10, 100)}


def test_landmarks_name_the_first_split_copy_and_the_position_of_the_fixed_vertex(
    numbered_mesh, numbered_vertices
):
    doc = landmarks_doc(numbered_vertices, numbered_mesh)

    validate("landmarks", doc)
    assert list(doc["points"]) == list(LANDMARKS)
    pronasale = doc["points"]["pronasale"]  # FLAME vertex 3526 is split vertex 1496 and again 5023
    assert pronasale == {"index": 5022 - 3526, "position": [352.6, 705.2, 1057.8]}
    assert doc["points"]["tragion_left"]["index"] == 5022 - DEFAULT_ANCHORS.tragion_left == 4462
    assert doc["points"]["tragion_right"]["index"] == 5022 - DEFAULT_ANCHORS.tragion_right == 3087


def test_the_tragion_numbers_in_the_table_are_the_frame_anchors():
    assert LANDMARKS["tragion_left"][0] == DEFAULT_ANCHORS.tragion_left == 560
    assert LANDMARKS["tragion_right"][0] == DEFAULT_ANCHORS.tragion_right == 1935


def test_tools_json_has_no_tools_and_counts_the_glb_vertices():
    doc = tools_doc(5118)

    validate("tools", doc)
    assert doc["tools"] == [] and doc["mesh"] == {"file": "head.glb", "vertex_count": 5118}


def test_the_three_files_are_written_and_the_views_look_at_the_middle_of_the_nose(
    numbered_mesh, numbered_vertices, tmp_path
):
    write_json_files(tmp_path, numbered_mesh, numbered_vertices)

    for name in ("landmarks", "views", "tools"):
        validate(name, json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8")))
    views = json.loads((tmp_path / "views.json").read_text(encoding="utf-8"))["views"]
    # nasion is vertex 3542 at (354.2, 708.4, 1062.6), pronasale 3526 at (352.6, 705.2, 1057.8)
    assert all(view["target"] == [353.4, 706.8, 1060.2] for view in views)


def test_a_falloff_across_a_seam_gives_both_copies_the_same_weight_and_vector():
    # FLAME vertices 0 and 2 lie on the diagonal of a split square: split vertices 0, 3 and 2, 4
    square = UVMesh(
        faces=np.array([[0, 1, 2], [3, 4, 5]]), uv=np.zeros((6, 2)), source=np.array([0, 1, 2, 0, 2, 3])
    )

    glb, weights, vectors = expand_to_copies(square, [2, 0], [1.0, 0.5], [[0, 1, 0], [0, 0, 1]])

    np.testing.assert_array_equal(glb, [0, 2, 3, 4])
    np.testing.assert_array_equal(weights, [0.5, 1.0, 0.5, 1.0])
    np.testing.assert_array_equal(vectors, [[0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0]])
    assert expand_to_copies(square, [1], [0.25])[2] is None  # no vectors in, none out
    with pytest.raises(ValueError, match="twice"):
        expand_to_copies(square, [1, 1], [0.1, 0.2])


@pytest.mark.assets
def test_the_picks_measure_like_a_nose_on_the_flame_mean_head():
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    from noseme_ml.embedding import Embedding
    from noseme_ml.fit.frame import head_frame
    from noseme_ml.flame import load_default

    flame, masks = load_default("cpu")
    mean = flame().numpy()[0].astype(np.float64)
    emb = Embedding.load(assets_dir() / "flame" / "mediapipe_dense_embedding.npz")
    points = dict(zip(emb.landmark_indices.tolist(), emb.points(mean, flame.faces.numpy()), strict=True))
    rot, origin = head_frame(mean, points[374], points[145])
    frame = (mean - origin) @ rot.T
    at = {name: frame[vertex] for name, (vertex, _) in LANDMARKS.items()}

    crease_mid = (at["alar_crease_left"] + at["alar_crease_right"]) / 2
    projection = at["pronasale"][2] - crease_mid[2]
    length = np.linalg.norm(at["pronasale"] - at["nasion"])
    np.testing.assert_allclose((at["tragion_left"] + at["tragion_right"]) / 2, 0, atol=0.1)
    assert 20 < projection < 30  # 26.6 mm when picked
    assert (
        0.55 < projection / length < 0.70
    )  # Goode ratio, 0.633 when picked (docs/AESTHETICS.md: 0.62 to 0.64)
    assert 30 < np.linalg.norm(at["alar_crease_left"] - at["alar_crease_right"]) < 38  # 30.5 mm
    assert at["pronasale"][2] == frame[masks["nose"].numpy() & (np.abs(mean[:, 0]) < 1.5)][:, 2].max()
    for name in ("alar", "alar_crease", "endocanthion", "tragion"):
        assert at[f"{name}_left"][0] > 0 > at[f"{name}_right"][0]  # +X is the person's left
