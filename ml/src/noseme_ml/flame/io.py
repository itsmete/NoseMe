"""Read the FLAME files: the model pickle, the vertex masks and the template mesh.

The pickles come from outside the repo, so they are read by an unpickler that only builds numpy arrays,
scipy sparse matrices and plain containers. Any other global (``os.system``, ``chumpy`` ...) is refused.
A ``chumpy`` array, as in the 2020 FLAME file, is read as a plain array without importing chumpy.
"""

from __future__ import annotations

import importlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Globals a FLAME pickle may use. numpy 1.x wrote ``numpy.core``, numpy 2.x writes ``numpy._core``.
_NUMPY = {"_reconstruct", "scalar", "_frombuffer", "ndarray", "dtype"}
_SPARSE = {"csc_matrix", "csr_matrix", "coo_matrix", "csc_array", "csr_array", "coo_array"}
_PLAIN = {
    ("collections", "OrderedDict"),
    ("builtins", "set"),
    ("__builtin__", "set"),  # the same, as Python 2 wrote it (FLAME 2020); pickle maps it to builtins.set
    ("builtins", "frozenset"),
    ("_codecs", "encode"),  # protocol 2 writes array bytes through it
}


class UnsafePickleError(pickle.UnpicklingError):
    """The pickle asks for a global that a FLAME file never needs."""


class _ChumpyArray:
    """Stands in for ``chumpy.ch.Ch``: keeps the pickled state, which holds the numbers under ``x``."""

    def __setstate__(self, state):
        self.state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        top = module.split(".")[0]
        if (module, name) in _PLAIN:
            return super().find_class(module, name)
        if top == "numpy" and name in _NUMPY:
            return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)
        if module.startswith("scipy.sparse") and name in _SPARSE:  # scipy moved these modules around
            return getattr(importlib.import_module("scipy.sparse"), name)
        if module.startswith("chumpy") and name == "Ch":
            return _ChumpyArray
        raise UnsafePickleError(f"refused to load global {module}.{name}")


def _plain(value):
    """Turn what the unpickler returned into numpy: sparse to dense, chumpy stand-in to its array."""
    if isinstance(value, _ChumpyArray):
        value = value.state["x"]
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value)


def load_pickle(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        return _Unpickler(fh, encoding="latin1").load()


@dataclass(frozen=True)
class FlameData:
    """The FLAME arrays in the file's own units (meters). ``shapedirs`` holds shape then expression."""

    v_template: np.ndarray  # (V, 3)
    shapedirs: np.ndarray  # (V, 3, 300 + 100)
    faces: np.ndarray  # (F, 3) int64
    j_regressor: np.ndarray  # (5, V) joints: global, neck, jaw, left eye, right eye
    weights: np.ndarray  # (V, 5) skinning weights
    posedirs: np.ndarray  # (V, 3, 36)
    kintree_table: np.ndarray  # (2, 5)

    n_shape: int = 300

    @property
    def n_expression(self) -> int:
        return self.shapedirs.shape[2] - self.n_shape


def load_flame(path: str | Path, n_shape: int = 300) -> FlameData:
    """Load ``flame2023_Open.pkl`` (or any FLAME pickle with the same keys) with the restricted reader.

    ``n_shape`` is how many ``shapedirs`` columns are identity shape (FLAME 2023: 300, then 100 expression).
    """
    raw = load_pickle(path)
    missing = {
        "v_template",
        "shapedirs",
        "f",
        "J_regressor",
        "weights",
        "posedirs",
        "kintree_table",
    } - raw.keys()
    if missing:
        raise ValueError(f"{path} is not a FLAME model, keys missing: {sorted(missing)}")
    data = FlameData(
        v_template=_plain(raw["v_template"]).astype(np.float64),
        shapedirs=_plain(raw["shapedirs"]).astype(np.float64),
        faces=_plain(raw["f"]).astype(np.int64),
        j_regressor=_plain(raw["J_regressor"]).astype(np.float64),
        weights=_plain(raw["weights"]).astype(np.float64),
        posedirs=_plain(raw["posedirs"]).astype(np.float64),
        kintree_table=_plain(raw["kintree_table"]).astype(np.int64),
        n_shape=n_shape,
    )
    n_vert = data.v_template.shape[0]
    if data.v_template.shape != (n_vert, 3) or data.shapedirs.shape[:2] != (n_vert, 3):
        raise ValueError(
            f"{path}: v_template {data.v_template.shape} and shapedirs {data.shapedirs.shape} disagree"
        )
    if not 0 < n_shape < data.shapedirs.shape[2]:
        raise ValueError(
            f"{path}: {data.shapedirs.shape[2]} shapedirs columns cannot hold {n_shape} shape PCs"
        )
    if data.j_regressor.shape[1] != n_vert or data.weights.shape[0] != n_vert:
        raise ValueError(f"{path}: J_regressor or weights do not match {n_vert} vertices")
    return data


def load_masks(path: str | Path) -> dict[str, np.ndarray]:
    """``FLAME_masks.pkl``: vertex index arrays by region name (``face``, ``nose``, ``lips`` ...)."""
    return {name: _plain(idx).astype(np.int64) for name, idx in load_pickle(path).items()}


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) and triangle indices (F, 3) of an OBJ, in file order. Texture indices are ignored."""
    verts, faces = [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f":
                idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
                faces.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
