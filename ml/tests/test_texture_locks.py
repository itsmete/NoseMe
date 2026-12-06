"""Hair as locks on a ball: the head never moves, the locks lie in layers inside the hair's volume."""

from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from noseme_ml.export.mesh import UVMesh
from noseme_ml.texture.hair import _off_person_mm
from noseme_ml.texture.locks import LockSettings, _drawn, _flow, hair_locks, lock_shade
from noseme_ml.texture.segment import BACKGROUND, HAIR
from noseme_ml.texture.texels import build_texel_map

RADIUS, HAIR_MM = 90.0, 20.0
UV_MM = 7.5 * RADIUS  # the ball's size on its UV map, the same around it and up it


def ball():
    """A 90 mm ball with 20 mm of hair on its upper half, as a UV mesh that is cut open down its back like
    the template: the vertices on the cut have a second copy on its other side."""
    shape = trimesh.creation.uv_sphere(radius=RADIUS, count=[32, 32])  # its poles in front and behind
    vertices, faces = np.asarray(shape.vertices), np.asarray(shape.faces).copy()
    turn = 2 * np.pi / 7.5
    x = np.where(np.abs(vertices[:, 0]) < 1e-9, 0.0, vertices[:, 0])  # the cut: x = 0 behind, on the +x side
    uv = np.stack([np.arctan2(x, vertices[:, 2]) / 7.5 + 0.5, vertices[:, 1] / UV_MM + 0.5], 1)
    source = np.arange(len(vertices))
    across = np.ptp(uv[faces][..., 0], axis=1) > 0.5  # faces of the -x side that touch the cut
    cut = np.unique(faces[across][uv[faces[across]][..., 0] > 0.5])
    copy = np.full(len(vertices), -1)
    copy[cut] = len(vertices) + np.arange(len(cut))
    faces[across] = np.where(copy[faces[across]] >= 0, copy[faces[across]], faces[across])
    uv, source = np.concatenate([uv, uv[cut] - [turn, 0.0]]), np.concatenate([source, cut])
    scalp = vertices[:, 1] > 0
    thickness = np.where(scalp, HAIR_MM, 0.0)
    grown = vertices * (1 + thickness / RADIUS)[:, None]
    return UVMesh(faces, uv, source), vertices, grown, thickness, scalp


def textured(mesh, vertices, above_mm, size=256):
    """The ball's texel map, and per texel: 1 where the texture is hair (higher than ``above_mm``), and a
    brightness."""
    texels = build_texel_map(mesh, size)
    height = (texels.bary[..., None] * vertices[mesh.source][texels.corners]).sum(1)[:, 1]
    hair = torch.as_tensor(height > above_mm, dtype=torch.float32)
    tone = torch.rand(len(hair), generator=torch.Generator().manual_seed(0))
    return texels, hair, tone, height


def test_the_head_never_moves_and_the_locks_come_after_it():
    mesh, vertices, grown, thickness, scalp = ball()
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    points, normals, uv, faces = locks.shell
    n = mesh.n_vertices
    assert np.array_equal(points[:n], vertices[mesh.source])  # skin and scalp alike: 0 mm
    assert np.array_equal(uv[:n], mesh.uv) and np.array_equal(faces[: len(mesh.faces)], mesh.faces)
    assert 2000 < len(points) - n < 16000  # locks, within the vertex budget
    assert len(points) == len(normals) == len(uv) and faces.max() == len(points) - 1
    assert np.allclose(np.linalg.norm(normals[n:], axis=1), 1, atol=1e-6)
    assert len(np.unique(faces[faces >= n])) == len(points) - n  # every lock vertex is in a face
    assert uv.min() >= 0 and uv.max() <= 1


def test_a_head_without_hair_gets_no_locks():
    mesh, vertices, _, thickness, scalp = ball()
    assert hair_locks(mesh, vertices, vertices, 0 * thickness, scalp) is None


def test_locks_lie_in_layers_between_the_head_and_the_hair_s_surface():
    mesh, vertices, grown, thickness, scalp = ball()
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    points = locks.points[mesh.n_vertices :]
    high = (np.linalg.norm(points, axis=1) - RADIUS)[points[:, 2] < 50]  # not where the front skin stops them
    cfg = LockSettings()
    assert high.min() > 0.5 * cfg.min_lift_mm - 0.4  # off the head (its facets lie a little inside the ball)
    assert high.max() < HAIR_MM * 1.1 + cfg.round_mm + 0.5  # and inside the hair
    assert np.percentile(high, 90) - np.percentile(high, 10) > 5  # real steps of depth, not one shell
    assert points[:, 1].min() > -15  # tips hang a little past the hairline, no further


def test_a_lock_has_an_upper_side_that_looks_out_and_an_underside_that_looks_at_the_head():
    mesh, vertices, grown, thickness, scalp = ball()
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    faces = locks.faces[len(mesh.faces) :]
    corners = locks.points[faces]
    front = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = (front * corners.mean(1)).sum(1) > 0
    rows = LockSettings().rows
    upper, under = 4 * (rows - 1) + 2, 2 * (rows - 1) + 1  # faces of each side of one lock
    assert len(faces) % (upper + under) == 0
    count = len(faces) // (upper + under) * upper
    assert out[:count].mean() > 0.97 and out[count:].mean() < 0.03
    normals = locks.normals[faces[:, 0]]
    assert ((normals * corners[:, 0]).sum(1) > 0)[:count].mean() > 0.95  # and the normals agree
    assert ((normals * corners[:, 0]).sum(1) < 0)[count:].mean() > 0.95


def test_a_lock_s_faces_never_span_the_cut_of_the_uv_map():
    mesh, vertices, grown, thickness, scalp = ball()
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    faces = locks.faces[len(mesh.faces) :]
    spread = np.ptp(locks.uv[faces][..., 0], axis=1)
    top = (
        np.hypot(locks.points[faces][..., 0], locks.points[faces][..., 2]).min(1) < 25
    )  # this ball's UV pole
    assert spread[~top].max() < 0.4


def test_no_lock_leaves_the_person_s_outline_in_a_photo():
    mesh, vertices, grown, thickness, scalp = ball()
    side, distance = 300, 600.0
    row, col = np.mgrid[0:side, 0:side]
    classes = np.full((side, side), BACKGROUND, np.uint8)
    classes[np.hypot(col - side / 2, row - side / 2) < RADIUS + 8] = HAIR  # the photo shows 8 mm, not 20
    camera = SimpleNamespace(
        rotation=np.diag([1.0, -1.0, -1.0]),
        translation=np.array([0.0, 0.0, distance]),
        focal_px=distance,
        center_px=(side / 2, side / 2),
    )
    locks = hair_locks(mesh, vertices, grown, thickness, scalp, views=[(classes, camera)])
    off = _off_person_mm(classes, camera, locks.points[mesh.n_vertices :])
    cfg = LockSettings()
    assert off.max() <= cfg.ceiling_mm + 2 * cfg.min_lift_mm + 1.0


def test_no_lock_passes_the_front_most_skin():
    mesh, vertices, _, _, _ = ball()
    scalp = vertices[:, 2] > 60  # hair on the very front
    thickness = np.where(scalp, HAIR_MM, 0.0)
    grown = vertices * (1 + thickness / RADIUS)[:, None]
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    assert locks.points[mesh.n_vertices :, 2].max() <= vertices[~scalp, 2].max() + 1e-9


def test_the_texture_s_hairline_cuts_the_locks():
    mesh, vertices, grown, thickness, scalp = ball()
    texels, hair, tone, _ = textured(mesh, vertices, 40.0)  # the texture is hair above y = 40 mm only
    locks = hair_locks(mesh, vertices, grown, thickness, scalp, texels, hair, tone)
    n = mesh.n_vertices
    assert locks.points[n:, 1].min() > 20  # no lock runs far past the texture's hair
    assert locks.uv[n:, 1].min() > 40 / UV_MM + 0.5 - 0.01  # and every lock reads hair texels


def test_the_flow_follows_the_strands_of_the_texture_and_runs_outward_elsewhere():
    cfg = LockSettings()
    x, y = torch.meshgrid(torch.arange(-80.0, 80.0, 0.5), torch.arange(-80.0, 80.0, 0.5), indexing="xy")
    at = torch.stack([x.reshape(-1), y.reshape(-1)], 1)
    combed = at[:, 0] > 0  # the right half is combed along y; the left half has no strands at all
    tone = torch.where(combed, 0.5 + 0.3 * torch.sin(at[:, 0] * 2.0), torch.full_like(at[:, 0], 0.5))
    flow, half, cell = _flow(at, tone, torch.ones(len(at)), 80.0, cfg)
    place = (np.arange(len(flow)) + 0.5) * cell - half
    gx, gy = np.meshgrid(place, place)
    right = (gx > 25) & (gx < 60) & (np.abs(gy) > 25) & (np.abs(gy) < 60)
    assert np.abs(flow[right][:, 1]).mean() > 0.95  # along the strands
    assert (flow[right][:, 1] * gy[right] > 0).mean() > 0.95  # and away from the crown, not toward it
    left = (gx < -25) & (gx > -60) & (np.abs(gy) < 60)
    outward = np.stack([gx, gy], -1)[left] / np.hypot(gx, gy)[left][:, None]
    assert (flow[left] * outward).sum(1).mean() > 0.9


def test_the_uppermost_triangle_is_the_one_drawn():
    corners = torch.tensor([[[2.0, 2.0], [28.0, 2.0], [2.0, 28.0]], [[10.0, 2.0], [30.0, 2.0], [10.0, 30.0]]])
    values = torch.tensor([[[0.2, 1.0]] * 3, [[0.9, 2.0]] * 3])
    image = _drawn(corners, values, 256).view(256, 256, 2)
    assert (
        image[5, 5, 1] == 1.0 and image[5, 15, 1] == 2.0 and abs(float(image[5, 15, 0]) - 0.9) < 1e-6
    )  # y, x
    assert image[30, 30, 0] == -1.0  # nothing drawn there


def test_the_shade_darkens_hair_in_layers_and_leaves_skin_alone():
    mesh, vertices, grown, thickness, scalp = ball()
    locks = hair_locks(mesh, vertices, grown, thickness, scalp)
    texels, hair, _, height = textured(mesh, vertices, 0.0, size=1024)
    shade = lock_shade(locks, texels, hair).numpy()
    assert np.all(shade[height <= 0] == 1.0)
    on_hair = shade[height > 25]  # clear of the hairline, where the shade fades out
    assert 0.35 < on_hair.min() and on_hair.max() < 1.12
    assert (on_hair < 0.8).mean() > 0.05 and (on_hair > 0.95).mean() > 0.2  # gaps and lower layers; lock tops
    near = shade[(height > 0) & (height < 0.7)]
    assert np.abs(near - 1).mean() < 0.6 * np.abs(on_hair - 1).mean()  # soft at the hairline
