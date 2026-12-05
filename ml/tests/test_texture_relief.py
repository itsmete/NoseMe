"""Relief on the hair: new vertices only where hair is, after the template's own, and no holes."""

import numpy as np
import trimesh

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.relief import clumps, hair_shell


def ball():
    """A 90 mm ball as a UV mesh (one split vertex per vertex) with 20 mm of hair on its upper half."""
    shape = trimesh.creation.icosphere(subdivisions=3, radius=90.0)
    vertices, faces = np.asarray(shape.vertices), np.asarray(shape.faces)
    uv = np.stack([np.arctan2(vertices[:, 0], vertices[:, 2]) / 6.3 + 0.5, vertices[:, 1] / 200 + 0.5], 1)
    thickness = np.where(vertices[:, 1] > 0, 20.0, 0.0)
    return UVMesh(faces, uv, np.arange(len(vertices))), vertices, thickness


def test_new_vertices_come_after_the_template_s_and_skin_never_moves():
    mesh, vertices, thickness = ball()
    points, normals, uv, faces = hair_shell(mesh, vertices, thickness)
    n = len(vertices)
    assert len(points) > n and len(points) == len(normals) == len(uv) and faces.max() == len(points) - 1
    assert np.array_equal(uv[:n], mesh.uv)
    skin = thickness == 0
    assert np.allclose(points[:n][skin], vertices[skin])
    moved = np.linalg.norm(points[:n] - vertices, axis=1)[~skin]
    assert 0.3 < moved.mean() < 2.5 and moved.max() <= 2.5 * 1.6 + 1e-6  # clumps, a few mm
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    used = np.unique(faces[faces >= n])
    assert len(used) == len(points) - n  # every new vertex is in a face
    assert (thickness[mesh.faces].min(1) > 0).sum() * 3 + len(mesh.faces) <= len(faces)  # hair faces cut in 4


def test_the_cut_mesh_has_no_holes_and_faces_keep_their_side():
    mesh, vertices, thickness = ball()
    points, _, _, faces = hair_shell(mesh, vertices, thickness)
    shell = trimesh.Trimesh(points, faces, process=False)
    assert shell.is_watertight and shell.is_winding_consistent and shell.volume > 0


def test_clumps_are_smooth_and_the_same_for_the_same_point():
    at = np.random.default_rng(0).uniform(-5, 5, (2000, 3))
    assert np.array_equal(clumps(at), clumps(at.copy()))
    assert np.abs(clumps(at + 0.01) - clumps(at)).max() < 0.1 and 0.3 < clumps(at).std() < 1.0


def test_no_hair_passes_the_front_most_skin():
    mesh, vertices, _ = ball()
    thickness = np.where(vertices[:, 2] > 60, 20.0, 0.0)  # hair on the very front
    points, _, _, _ = hair_shell(mesh, vertices + [0, 0, 1.0] * (thickness[:, None] / 2), thickness)
    skin = thickness == 0
    hair = np.r_[~skin, np.ones(len(points) - len(vertices), bool)]
    assert points[hair, 2].max() <= vertices[skin, 2].max() - 1.0 + 1e-9
