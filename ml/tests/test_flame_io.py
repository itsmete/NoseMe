"""The FLAME readers: they build numpy arrays from a pickle and refuse everything else."""

import os
import pickle
import sys
import types

import numpy as np
import pytest
import scipy.sparse

from noseme_ml.doctor import assets_dir
from noseme_ml.flame import UnsafePickleError, load_flame, load_masks, read_obj

N_VERT, N_SHAPE, N_EXPR = 6, 3, 2


def tiny_flame_dict(rng: np.random.Generator) -> dict:
    return {
        "v_template": rng.normal(size=(N_VERT, 3)),
        "shapedirs": rng.normal(size=(N_VERT, 3, N_SHAPE + N_EXPR)),
        "f": np.array([[0, 1, 2], [2, 1, 3], [3, 4, 5]], dtype=np.uint32),
        "J_regressor": scipy.sparse.csc_matrix(rng.random((5, N_VERT))),
        "weights": rng.random((N_VERT, 5)),
        "posedirs": rng.normal(size=(N_VERT, 3, 36)),
        "kintree_table": np.array([[4294967295, 0, 1, 1, 1], [0, 1, 2, 3, 4]], dtype=np.uint32),
    }


def test_flame_pickle_loads_as_float64_arrays_with_a_dense_joint_regressor(tmp_path):
    raw = tiny_flame_dict(np.random.default_rng(0))
    path = tmp_path / "flame.pkl"
    path.write_bytes(pickle.dumps(raw, protocol=2))

    data = load_flame(path, n_shape=N_SHAPE)

    np.testing.assert_array_equal(data.v_template, raw["v_template"])
    np.testing.assert_array_equal(data.shapedirs, raw["shapedirs"])
    np.testing.assert_array_equal(data.j_regressor, raw["J_regressor"].toarray())
    assert data.faces.dtype == np.int64 and data.faces.tolist() == raw["f"].tolist()
    assert data.kintree_table.dtype == np.int64
    assert (data.n_shape, data.n_expression) == (N_SHAPE, N_EXPR)


def test_pickle_that_would_run_a_command_is_refused_and_does_not_run(tmp_path):
    marker = tmp_path / "ran"

    class Evil:
        def __reduce__(self):
            return os.system, (f"touch {marker}",)

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps({"v_template": Evil()}))

    with pytest.raises(UnsafePickleError, match="posix.system|os.system"):
        load_flame(path)
    assert not marker.exists()


def test_chumpy_array_is_read_without_chumpy_installed(tmp_path):
    module = types.ModuleType("chumpy.ch")

    class Ch:  # what chumpy pickles: an object whose state holds the numbers under "x"
        pass

    Ch.__module__, Ch.__qualname__ = "chumpy.ch", "Ch"
    module.Ch = Ch
    sys.modules["chumpy"], sys.modules["chumpy.ch"] = types.ModuleType("chumpy"), module
    try:
        raw = tiny_flame_dict(np.random.default_rng(1))
        shapedirs = Ch()
        shapedirs.__dict__.update(x=raw["shapedirs"])
        path = tmp_path / "flame2020.pkl"
        path.write_bytes(pickle.dumps({**raw, "shapedirs": shapedirs}, protocol=2))
    finally:
        del sys.modules["chumpy"], sys.modules["chumpy.ch"]

    data = load_flame(path, n_shape=N_SHAPE)

    np.testing.assert_array_equal(data.shapedirs, raw["shapedirs"])


def test_a_set_pickled_by_python_2_is_read_as_in_the_flame_2020_file(tmp_path):
    raw = tiny_flame_dict(np.random.default_rng(2))
    path = tmp_path / "flame2020.pkl"
    path.write_bytes(pickle.dumps({**raw, "bs_style": {"lbs"}}, protocol=2))  # protocol 2 writes __builtin__
    assert b"__builtin__" in path.read_bytes()

    data = load_flame(path, n_shape=N_SHAPE)

    np.testing.assert_array_equal(data.v_template, raw["v_template"])


def test_pickle_without_flame_keys_names_what_is_missing(tmp_path):
    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps({"v_template": np.zeros((4, 3))}))

    with pytest.raises(ValueError, match="shapedirs"):
        load_flame(path)


def test_masks_come_back_as_int64_index_arrays(tmp_path):
    path = tmp_path / "masks.pkl"
    path.write_bytes(pickle.dumps({"nose": np.array([5, 7, 9]), "lips": np.array([1, 2], dtype=np.int32)}))

    masks = load_masks(path)

    assert masks["nose"].tolist() == [5, 7, 9]
    assert masks["lips"].dtype == np.int64


def test_obj_reader_splits_quads_and_ignores_texture_and_normal_indices(tmp_path):
    path = tmp_path / "q.obj"
    path.write_text(
        "# comment\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"
        "f 1/1/1 2/1/1 3/1/1 4/1/1\nf 1//1 3//1 2//1\n"
    )

    verts, faces = read_obj(path)

    assert verts.shape == (4, 3)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 2, 1]]


@pytest.mark.assets
def test_real_flame_2023_open_has_the_documented_structure():
    path = assets_dir() / "flame" / "flame2023_Open.pkl"
    if not path.exists():
        pytest.skip("flame2023_Open.pkl is not downloaded yet")

    data = load_flame(path)

    assert data.v_template.shape == (5023, 3)
    assert data.faces.shape == (9976, 3)
    assert data.shapedirs.shape == (5023, 3, 400)
    assert data.j_regressor.shape == (5, 5023)
    assert data.posedirs.shape == (5023, 3, 36)
    template_faces = read_obj(assets_dir() / "flame" / "head_template.obj")[1]
    np.testing.assert_array_equal(data.faces, template_faces)  # the UV template shares the topology
