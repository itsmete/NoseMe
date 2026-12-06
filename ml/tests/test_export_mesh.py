"""The mesh files: a 4-vertex square with a UV seam, worked out by hand, then the real FLAME template."""

import io

import numpy as np
import pytest
from PIL import Image as PILImage
from pygltflib import GLTF2

from noseme_ml.doctor import assets_dir
from noseme_ml.export import load_uv_mesh, write_mesh_files

# A square of 10 mm in the XY plane, counter-clockwise seen from +Z: faces (0 1 2) and (0 2 3). Triangle A
# and triangle B have their own UV islands, so FLAME vertices 0 and 2 (on the diagonal) are split in two.
SQUARE_OBJ = """\
vt 0.0 0.0
vt 0.5 0.0
vt 0.5 0.5
vt 0.6 0.0
vt 1.0 0.4
vt 0.6 0.4
f 1/1 2/2 3/3
f 1/4 3/5 4/6
"""
SQUARE_MM = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
GREY = np.full((4, 4, 3), 128, dtype=np.uint8)


@pytest.fixture
def square(tmp_path):
    (tmp_path / "template.obj").write_text(SQUARE_OBJ)
    return load_uv_mesh(tmp_path / "template.obj")


def read_glb(path):
    gltf = GLTF2.load(str(path))
    blob = gltf.binary_blob()

    def accessor(i):
        a, view = gltf.accessors[i], gltf.bufferViews[gltf.accessors[i].bufferView]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a.type]
        dtype = {5126: "<f4", 5125: "<u4"}[a.componentType]
        return np.frombuffer(blob, dtype, a.count * width, view.byteOffset).reshape(a.count, width)

    return gltf, blob, accessor


def test_every_vt_line_is_one_vertex_and_a_seam_vertex_has_two_copies(square):
    assert square.n_vertices == 6
    np.testing.assert_array_equal(square.source, [0, 1, 2, 0, 2, 3])
    np.testing.assert_array_equal(square.faces, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(square.first_copy(4), [0, 1, 2, 5])  # FLAME vertex 3 is the 6th copy


def test_a_flame_vertex_in_no_face_is_refused(square):
    with pytest.raises(ValueError, match="no face"):
        square.first_copy(5)


def test_glb_is_one_primitive_in_meters_with_a_flipped_v_and_the_texture_inside(square, tmp_path):
    write_mesh_files(tmp_path, square, SQUARE_MM, GREY)

    gltf, blob, accessor = read_glb(tmp_path / "head.glb")

    assert len(gltf.meshes) == 1 and len(gltf.meshes[0].primitives) == 1
    prim = gltf.meshes[0].primitives[0]
    assert (prim.attributes.POSITION, prim.attributes.NORMAL, prim.attributes.TEXCOORD_0) == (0, 1, 2)
    np.testing.assert_allclose(accessor(0), SQUARE_MM[[0, 1, 2, 0, 2, 3]] / 1000, atol=1e-7)  # 10 mm = 0.01
    np.testing.assert_allclose(accessor(1), [[0, 0, 1]] * 6, atol=1e-6)  # flat square facing +Z
    np.testing.assert_allclose(accessor(2)[4], [1.0, 1 - 0.4], atol=1e-6)  # v is flipped for glTF
    np.testing.assert_array_equal(accessor(3).ravel(), [0, 1, 2, 3, 4, 5])
    assert len(gltf.materials) == 1 and gltf.materials[0].pbrMetallicRoughness.baseColorTexture.index == 0
    image = gltf.images[0]
    view = gltf.bufferViews[image.bufferView]
    assert (
        blob[view.byteOffset : view.byteOffset + view.byteLength] == (tmp_path / "texture.png").read_bytes()
    )


def test_the_two_copies_of_a_seam_vertex_share_position_and_normal(square, tmp_path):
    bent = SQUARE_MM.copy()
    bent[2, 2] = 4.0  # lift one corner: the normals now differ from vertex to vertex
    write_mesh_files(tmp_path, square, bent, GREY)

    _, _, accessor = read_glb(tmp_path / "head.glb")

    for first, second in ((0, 3), (2, 4)):
        np.testing.assert_array_equal(accessor(0)[first], accessor(0)[second])
        np.testing.assert_array_equal(accessor(1)[first], accessor(1)[second])
    assert np.abs(accessor(1)[0] - accessor(1)[1]).max() > 0.01
    np.testing.assert_allclose(np.linalg.norm(accessor(1), axis=1), 1.0, atol=1e-6)


def test_obj_and_mtl_hold_the_same_model_and_name_the_texture(square, tmp_path):
    write_mesh_files(tmp_path, square, SQUARE_MM, GREY)

    obj = (tmp_path / "head.obj").read_text().splitlines()

    assert obj[:2] == ["mtllib head.mtl", "usemtl texture"]
    corners = SQUARE_MM[[0, 1, 2, 0, 2, 3]] / 1000  # the split vertices in vt order, in meters
    assert obj[2:8] == [f"v {px:.6f} {py:.6f} {pz:.6f}" for px, py, pz in corners]
    assert obj[8] == "vt 0.000000 0.000000"  # the OBJ keeps v pointing up
    assert obj[-2:] == ["f 1/1/1 2/2/2 3/3/3", "f 4/4/4 5/5/5 6/6/6"]
    assert "map_Kd texture.png" in (tmp_path / "head.mtl").read_text().splitlines()


@pytest.mark.assets
def test_the_real_template_splits_5023_vertices_into_5118(tmp_path):
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("run scripts/fetch_assets.sh first")
    from noseme_ml.flame import load_default

    mesh = load_uv_mesh()
    flame, _ = load_default("cpu")
    vertices = flame().numpy()[0]
    write_mesh_files(tmp_path, mesh, vertices, GREY)

    _, _, accessor = read_glb(tmp_path / "head.glb")
    assert (mesh.n_vertices, len(mesh.faces)) == (5118, 9976)
    assert len(mesh.first_copy(flame.n_vertices)) == 5023
    np.testing.assert_array_equal(mesh.flame_faces, flame.faces.numpy())  # same triangles as FLAME
    np.testing.assert_allclose(accessor(0), vertices[mesh.source] / 1000, atol=1e-6)
    assert accessor(1)[:, 2].max() > 0.9  # the nose tip normal looks forward (+Z in FLAME's own frame)


def test_the_skin_normal_map_is_a_second_image_in_the_glb_only(square, tmp_path):
    relief = np.zeros((4, 4, 3), dtype=np.uint8)
    relief[..., :2], relief[..., 2] = 128, 255
    relief[1, 2] = (150, 100, 240)
    write_mesh_files(tmp_path, square, SQUARE_MM, GREY, normal_rgb=relief)

    gltf, blob, _ = read_glb(tmp_path / "head.glb")

    material = gltf.materials[0]
    assert material.pbrMetallicRoughness.baseColorTexture.index == 0
    assert (material.normalTexture.index, material.normalTexture.scale) == (1, 1.0)
    assert [t.source for t in gltf.textures] == [0, 1] and len(gltf.images) == 2
    assert gltf.samplers[gltf.textures[0].sampler].minFilter == 9729  # the color as before: LINEAR
    assert gltf.samplers[gltf.textures[1].sampler].minFilter == 9987  # the relief mipmapped
    view = gltf.bufferViews[gltf.images[1].bufferView]
    png = blob[view.byteOffset : view.byteOffset + view.byteLength]
    np.testing.assert_array_equal(np.asarray(PILImage.open(io.BytesIO(png))), relief)
    assert "map_Bump" not in (tmp_path / "head.mtl").read_text()
    written = sorted(p.name for p in tmp_path.iterdir() if p.name != "template.obj")
    assert written == ["head.glb", "head.mtl", "head.obj", "texture.png"]


def test_without_a_normal_map_the_glb_has_the_one_texture_as_before(square, tmp_path):
    write_mesh_files(tmp_path, square, SQUARE_MM, GREY)

    gltf, _, _ = read_glb(tmp_path / "head.glb")

    assert gltf.materials[0].normalTexture is None and len(gltf.images) == len(gltf.textures) == 1
