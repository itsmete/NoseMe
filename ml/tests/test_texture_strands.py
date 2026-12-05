"""The made hair: strands that run from the crown, the same for the same point of the head."""

import numpy as np
import torch

from noseme_ml.texture.strands import CROWN, strand_detail


def cap(n: int = 20000, seed: int = 0):
    """Points on the back of a 95 mm head, and at each the direction away from the crown along the surface."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = q[(q[:, 2] < -0.2) & (q[:, 1] > -0.3)]
    axis = np.array(CROWN) / np.linalg.norm(CROWN)
    away = -(axis - (q @ axis)[:, None] * q)  # the crown's direction, laid onto the sphere, turned around
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    return torch.tensor(95.0 * q, dtype=torch.float32), torch.tensor(away, dtype=torch.float32)


def together(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.corrcoef(a.numpy(), b.numpy())[0, 1])


def test_strands_run_from_the_crown_not_across():
    points, away = cap()
    across = torch.linalg.cross(torch.nn.functional.normalize(points, dim=1), away)
    middle = torch.zeros(3)
    fine, locks = strand_detail(points, middle)
    for layer in (fine, locks):
        assert abs(float(layer.mean())) < 0.05 and abs(float(layer.std()) - 1) < 0.05
    along_fine, along_locks = strand_detail(points + 1.5 * away, middle)
    across_fine, across_locks = strand_detail(points + 1.5 * across, middle)
    assert together(fine, along_fine) > together(fine, across_fine) + 0.3  # 1.5 mm on: the same strand
    assert together(locks, along_locks) > 0.9  # a lock is long


def test_the_same_point_gets_the_same_strand_whatever_else_is_asked():
    points, _ = cap()
    fine, _ = strand_detail(points, torch.zeros(3))
    part, _ = strand_detail(points[:500], torch.zeros(3))
    # Each layer is scaled by the spread of the points asked for, so only the pattern must agree.
    assert together(fine[:500], part) > 0.98


def test_the_noise_has_no_seam_on_the_map_lines_through_the_crown():
    from noseme_ml.texture.strands import _tiled

    n = 64
    pattern = torch.rand(n, n, generator=torch.Generator().manual_seed(0)) * 2 - 1
    pattern = torch.nn.functional.pad(pattern[None], (1, 1, 1, 1), mode="circular")[0]
    along = torch.linspace(-150.0, 150.0, 4001)
    for axis in (0, 1):  # across x = 0, then across y = 0, where the tile wraps
        for side in (1e-3, 0.25):
            before, after = torch.zeros(len(along), 2), torch.zeros(len(along), 2)
            before[:, 1 - axis], after[:, 1 - axis] = along, along
            before[:, axis], after[:, axis] = -side, side
            a, b = _tiled(pattern, before), _tiled(pattern, after)
            assert float((a - b).abs().max()) < 4.1 * side  # no jump: neighbors differ by 2 at most
            far = before.clone()
            far[:, axis] = 20.3  # in the middle of a tile
            assert abs(float(a.std() / _tiled(pattern, far).std()) - 1) < 0.15  # and as strong as elsewhere
    cells = torch.rand(5000, 2, generator=torch.Generator().manual_seed(1)) * 400 - 200
    assert torch.allclose(_tiled(pattern, cells), _tiled(pattern, cells + n), atol=1e-4)  # it tiles
