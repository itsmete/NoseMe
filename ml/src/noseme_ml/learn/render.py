"""Image-level synthetic heads (#74): FLAME drawn with a plain skin, then the real MediaPipe finds landmarks.

A small z-buffer rasterizer in torch draws the true head of ``render_scene`` through its true cameras. The
skin is procedural (FLAME masks only, no texture asset): tone, lips, brows, sclera, iris and pupil, lit from a
random side. MediaPipe then sees it as a photo, so its own errors and the embedding's end up in the views.
"""

from __future__ import annotations

from functools import partial

import cv2
import numpy as np
import torch

from noseme_ml.eval.harness import BASE_VIEWS, DISTANCE_MM, FOCAL_35MM, VIEW_AZIMUTH, World
from noseme_ml.fit.camera import focal_px
from noseme_ml.fit.observation import ViewObservation
from noseme_ml.fit.synthetic import Scene, render_scene
from noseme_ml.flame import vertex_normals

SIZE = (1000, 1333)  # width, height: the default of render_scene


def skin(verts: np.ndarray, masks: dict, rng: np.random.Generator) -> np.ndarray:
    """(V, 3) albedo in 0..1: a random skin tone, darker lips, brows, and eyes looking ahead."""
    tone = np.array([0.86, 0.67, 0.56]) * rng.uniform(0.55, 1.1) * rng.uniform(0.93, 1.07, 3)
    col = np.tile(tone, (len(verts), 1))
    lips = verts[masks["lips"]] - verts[masks["lips"]].mean(0)
    col[masks["lips"][(lips[:, 0] / 25) ** 2 + (lips[:, 1] / 8) ** 2 < 1]] = tone * [0.85, 0.6, 0.6]
    for side in ("left", "right"):
        ball, region = masks[f"{side}_eyeball"], masks[f"{side}_eye_region"]
        center = verts[ball].mean(0)
        ahead = (verts[ball] - center)[:, 2] / np.linalg.norm(verts[ball] - center, axis=1)
        col[ball] = [0.9, 0.88, 0.85]
        col[ball[ahead > 0.88]] = np.array([0.36, 0.24, 0.14]) * rng.uniform(0.5, 1.3)
        col[ball[ahead > 0.985]] = 0.05
        p = verts[region] - center
        col[region[(p[:, 1] > 11) & (p[:, 1] < 16) & (np.abs(p[:, 0]) < 19)]] = [0.22, 0.16, 0.12]
    return col.clip(0, 1)


@torch.no_grad()
def rasterize(verts, faces, rot, trans, size=SIZE):
    """What each pixel sees: camera vertices (V, 3), the triangle per pixel (H*W, -1 for none) and its
    barycentric weights (H*W, 3)."""
    (w, h), dev = size, faces.device
    cam = torch.as_tensor(verts @ rot.T + trans, dtype=torch.float32, device=dev)
    xy = cam[:, :2] / cam[:, 2:] * focal_px(FOCAL_35MM, w, h) + cam.new_tensor([w / 2, h / 2])
    tri, depth = xy[faces], cam[faces, 2]  # (F, 3, 2), (F, 3)
    lo = tri.min(1).values.floor()
    span = int((tri.max(1).values - lo).max()) + 2
    grid = torch.stack(torch.meshgrid([torch.arange(span, device=dev)] * 2, indexing="xy"), -1).flatten(0, 1)
    zbuf = torch.full((h * w,), float("inf"), device=dev)
    hit_face = torch.full((h * w,), -1, device=dev)
    hit_bary = torch.zeros(h * w, 3, device=dev)
    for part in torch.arange(len(faces), device=dev).split(max(1, 2**22 // span**2)):
        pix = lo[part, None] + grid + 0.5  # (f, span^2, 2) pixel centers near each triangle
        a, b, c = (tri[part, k, None] for k in range(3))
        area = (b - a)[..., 0] * (c - a)[..., 1] - (b - a)[..., 1] * (c - a)[..., 0]
        u, v = b - pix, c - pix
        bary = torch.stack([u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
                            v[..., 0] * (a - pix)[..., 1] - v[..., 1] * (a - pix)[..., 0]], -1)  # fmt: skip
        bary = torch.cat([bary, area[..., None] - bary.sum(-1, keepdim=True)], -1) / area[..., None]
        inside = (bary >= 0).all(-1) & (pix[..., 0] < w) & (pix[..., 1] < h) & (pix >= 0).all(-1)
        flat = (pix[..., 1].long() * w + pix[..., 0].long())[inside]
        z = (bary * depth[part, None]).sum(-1)[inside]
        zbuf.scatter_reduce_(0, flat, z, "amin")
        win = z <= zbuf[flat]
        hit_face[flat[win]] = part[:, None].expand_as(inside)[inside][win]
        hit_bary[flat[win]] = bary[inside][win]
    return cam, hit_face, hit_bary


def load_skin(path, device) -> tuple:
    """A baked ``texture.png`` (the UV layout of ``head_template.obj``) as a skin for ``draw``: the image
    (S, S, 3) in 0..1, the UV of each split vertex and the split-vertex triangles."""
    from noseme_ml.export.mesh import load_uv_mesh

    mesh = load_uv_mesh()
    image = cv2.resize(cv2.imread(str(path)), (1024, 1024), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    as_tensor = partial(torch.as_tensor, device=device)
    return as_tensor(image).float() / 255, as_tensor(mesh.uv).float(), as_tensor(mesh.faces)


@torch.no_grad()
def draw(verts, faces, albedo, rot, trans, rng, size=SIZE, texture=None) -> np.ndarray:
    """(H, W, 3) uint8 photo of the head: perspective, z-buffer, Gouraud albedo, Lambert light.

    ``texture`` (``load_skin``) replaces ``albedo``: its light is baked in, so only a mild shade is added.
    """
    (w, h), dev = size, faces.device
    cam, hit_face, hit_bary = rasterize(verts, faces, rot, trans, size)
    seen = hit_face >= 0
    corner, weight = faces[hit_face[seen]], hit_bary[seen, :, None]
    unit = torch.nn.functional.normalize
    normal = unit((vertex_normals(cam[None], faces)[0][corner] * weight).sum(1), dim=-1)
    light = unit(cam.new_tensor([rng.normal(0, 0.4), rng.normal(-0.3, 0.3), -1]), dim=0)
    shade = rng.uniform(0.35, 0.55) + rng.uniform(0.45, 0.6) * (normal @ light).clamp_min(0)
    image = torch.full((h * w, 3), rng.uniform(0.3, 0.8), device=dev)
    if texture is None:
        color = (cam.new_tensor(albedo)[corner] * weight).sum(1)
    else:
        picture, uv, uv_faces = texture
        shade = rng.uniform(0.75, 0.95) + rng.uniform(0.1, 0.3) * (normal @ light).clamp_min(0)
        at = (uv[uv_faces[hit_face[seen]]] * weight).sum(1) * (len(picture) - 1)
        color = picture[(len(picture) - 1 - at[:, 1]).round().long(), at[:, 0].round().long()]
    image[seen] = color * shade[:, None]
    return (image.clamp(0, 1).reshape(h, w, 3) * 255).byte().cpu().numpy()


def mediapipe_scenes(
    world: World, masks: dict, detector, n: int, seed: int, views=BASE_VIEWS, skins=()
) -> list[Scene]:
    """``make_scenes`` heads (the same for one ``seed``) whose landmarks MediaPipe found in their renders.

    ``skins`` (``load_skin``) are used in turn, head ``i`` gets skin ``i % len(skins)``; none: the plain skin.
    """
    faces, scenes = world.model.flame.faces, []
    for i in range(n):
        camera = {"azimuths": tuple(VIEW_AZIMUTH[v] for v in views), "distance": DISTANCE_MM}
        truth = render_scene(world.model, world.eyeballs, np.random.default_rng([seed, i]), **camera)
        look = np.random.default_rng([seed, i, 7])
        albedo, photos = skin(truth.vertices, masks, look), []
        for rot, trans in zip(truth.rotation, truth.translation, strict=True):
            texture = skins[i % len(skins)] if skins else None
            photo = draw(truth.vertices, faces, albedo, rot, trans, look, texture=texture)
            found = detector.detect(photo, max_side=1024)
            if found.found:
                photos.append(ViewObservation(found.landmarks, SIZE, FOCAL_35MM))
        if len(photos) == len(views):
            truth.views = photos
            scenes.append(truth)
    return scenes
