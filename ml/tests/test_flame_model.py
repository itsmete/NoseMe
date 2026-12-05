"""The torch FLAME forward, checked against numbers worked out here with plain numpy."""

import numpy as np
import pytest
import torch
import trimesh

from noseme_ml.doctor import assets_dir
from noseme_ml.flame import Flame, FlameData, load_default, read_obj, rigid, vertex_mask, vertex_normals

N_VERT, N_SHAPE, N_EXPR = 5, 3, 2


@pytest.fixture
def data() -> FlameData:
    rng = np.random.default_rng(3)
    return FlameData(
        v_template=rng.normal(size=(N_VERT, 3)) * 0.1,  # meters
        shapedirs=rng.normal(size=(N_VERT, 3, N_SHAPE + N_EXPR)) * 0.01,
        faces=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]),
        j_regressor=rng.random((5, N_VERT)),
        weights=rng.random((N_VERT, 5)),
        posedirs=np.zeros((N_VERT, 3, 36)),
        kintree_table=np.zeros((2, 5), dtype=np.int64),
        n_shape=N_SHAPE,
    )


def test_vertices_are_template_plus_shape_and_expression_offsets_in_millimeters(data):
    shape, expr = np.array([[0.5, -1.0, 2.0]]), np.array([[1.5, -0.5]])
    expected = data.v_template.copy()
    for k in range(N_SHAPE):
        expected += shape[0, k] * data.shapedirs[:, :, k]
    for k in range(N_EXPR):
        expected += expr[0, k] * data.shapedirs[:, :, N_SHAPE + k]

    got = Flame(data)(torch.tensor(shape), torch.tensor(expr))

    np.testing.assert_allclose(got[0].numpy(), expected * 1000.0, atol=1e-3)  # float32 on mm values


def test_no_coefficients_give_the_template(data):
    got = Flame(data)()
    np.testing.assert_allclose(got[0].numpy(), data.v_template * 1000.0, atol=1e-3)


def test_a_shorter_shape_vector_uses_only_the_leading_components(data):
    model = Flame(data)
    short = model(torch.tensor([[1.0, 2.0]]))
    full = model(torch.tensor([[1.0, 2.0, 0.0]]))
    torch.testing.assert_close(short, full)


def test_every_item_of_a_batch_is_evaluated_on_its_own(data):
    model = Flame(data)
    shape = torch.randn(4, N_SHAPE)
    batch = model(shape)
    for i in range(4):
        torch.testing.assert_close(batch[i], model(shape[i : i + 1])[0])


def test_gradient_of_a_vertex_wrt_shape_is_its_basis_vector(data):
    shape = torch.zeros(1, N_SHAPE, requires_grad=True)
    Flame(data)(shape)[0, 2, 1].backward()  # y of vertex 2
    np.testing.assert_allclose(shape.grad[0].numpy(), data.shapedirs[2, 1, :N_SHAPE] * 1000.0, rtol=1e-5)


def test_joints_are_the_regressor_applied_to_the_vertices(data):
    model = Flame(data)
    verts = model(torch.tensor([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(
        model.joints(verts)[0].numpy(), data.j_regressor @ verts[0].numpy().astype(np.float64), atol=1e-3
    )


def test_rigid_rotates_a_quarter_turn_about_y_then_translates():
    points = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    quarter_turn_y = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]])
    got = rigid(points, quarter_turn_y, torch.tensor([[10.0, 0.0, 0.0]]))
    # x axis goes to -z, z axis goes to +x
    torch.testing.assert_close(got, torch.tensor([[[10.0, 0.0, -1.0], [11.0, 0.0, 0.0]]]))


def test_sphere_vertex_normals_point_away_from_the_center():
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=50.0)
    verts = torch.tensor(sphere.vertices, dtype=torch.float32)[None]
    normals = vertex_normals(verts, torch.tensor(sphere.faces))[0]
    radial = torch.nn.functional.normalize(verts[0], dim=-1)
    assert (normals * radial).sum(-1).min() > 0.99


def test_vertex_mask_marks_exactly_the_listed_vertices():
    mask = vertex_mask(np.array([1, 3]), 5)
    assert mask.tolist() == [False, True, False, True, False]


@pytest.mark.assets
def test_template_normals_at_the_nose_tip_point_forward_and_the_head_looks_along_plus_z():
    folder = assets_dir() / "flame"
    verts, faces = read_obj(folder / "head_template.obj")
    normals = vertex_normals(torch.tensor(verts, dtype=torch.float32)[None], torch.tensor(faces))[0]
    tip = int(np.argmax(verts[:, 2]))  # the nose is the most forward point of a FLAME head
    assert normals[tip, 2] > 0.5
    assert verts[tip, 2] > verts[:, 2].mean()


@pytest.mark.assets
def test_real_flame_2023_is_in_millimeters_and_a_head_tall():
    if not (assets_dir() / "flame" / "flame2023_Open.pkl").exists():
        pytest.skip("flame2023_Open.pkl is not downloaded yet")
    model, masks = load_default("cpu")
    verts = model()[0]
    extent = verts.max(0).values - verts.min(0).values
    assert 150 < extent[0] < 260  # width of a head with ears, mm
    assert 150 < extent[1] < 330  # head and neck, mm
    assert masks["nose"].sum() == 379
    assert (model.n_shape, model.n_expression) == (300, 100)


@pytest.mark.gpu
def test_forward_on_the_gpu_matches_the_cpu(data):
    model = Flame(data)
    shape, expr = torch.randn(3, N_SHAPE), torch.randn(3, N_EXPR)
    cpu = model(shape, expr)
    gpu = model.to("cuda")(shape.cuda(), expr.cuda()).cpu()
    torch.testing.assert_close(gpu, cpu, atol=1e-3, rtol=1e-5)
