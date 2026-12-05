"""The landmark view of FLAME must give what the full forward pass and the embedding layer would."""

import pytest
import torch

from noseme_ml.fit.synthetic import toy_head


@pytest.fixture(scope="module")
def head():
    model, ids, eyeballs = toy_head(n_landmarks=120)
    return model, ids, eyeballs


def test_landmark_points_equal_the_embedding_of_the_full_forward(head):
    model, _, _ = head
    shape = torch.tensor([0.5, -1.0, 0.3, 0.8, -0.2, 1.1], dtype=torch.float64)
    expr = torch.tensor([0.7, -0.4], dtype=torch.float64)

    fast = model.points(shape, expr)

    full = model.flame(shape[None].float(), expr[None].float())
    slow = model.layer(full)[0].double()
    torch.testing.assert_close(fast, slow, atol=1e-3, rtol=0)  # float32 forward on values of 100 mm


def test_the_mean_head_is_the_template_at_the_landmarks(head):
    model, _, _ = head
    zero_s = torch.zeros(6, dtype=torch.float64)
    zero_e = torch.zeros(2, dtype=torch.float64)
    template = model.layer(model.flame.template[None])[0].double()
    torch.testing.assert_close(model.points(zero_s, zero_e), template)


def test_landmark_normals_are_unit_length_and_point_out_of_the_head(head):
    model, _, _ = head
    zero_s, zero_e = torch.zeros(6, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)

    normals = model.normals(zero_s, zero_e)

    assert torch.allclose(normals.norm(dim=-1), torch.ones(normals.shape[0], dtype=torch.float64), atol=1e-5)
    outward = torch.nn.functional.normalize(model.points(zero_s, zero_e), dim=-1)  # sphere: radial is outward
    assert (normals * outward).sum(-1).min() > 0.9
