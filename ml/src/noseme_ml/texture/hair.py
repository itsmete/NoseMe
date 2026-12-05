"""Hair volume: push the scalp out to where the photos still show hair.

FLAME is a bald head. Two things are read from the photos (segmenter class HAIR):

- **How thick.** For every scalp vertex near the head's outline in a photo, step outward along its normal
  (``step_mm`` at a time) and count how far the photo still shows hair there. Only vertices whose normal runs
  nearly across the view ray count: there a step outward moves across the outline in the photo.
- **Where.** A scalp vertex that faces a camera is covered when the photo shows hair where it lands.

Between the measured spots each vertex takes the mean of its neighbors (solved exactly), and high on the
head never less than the person's median: the crown, which no photo sees edge-on, stays round and keeps the
volume of the sides. Toward the nape that floor runs out, as cut hair does. Then the grown head is fitted
to the photos' outlines in a few rounds, since the first measure stops at any gap in the hair. The
thickness fades to zero over ``fade_mm`` toward the edge of the scalp and wherever the photos show skin,
so the hairline is soft and the face is never moved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve

from noseme_ml.texture.segment import HAIR


@dataclass(frozen=True)
class HairSettings:
    step_mm: float = 2.0
    max_mm: float = 55.0  # thicker than this is a hat or a bad mask
    across_view: float = 0.35  # |cos| between normal and view ray below which a vertex is on the outline
    facing_view: float = 0.3  # cos above which a vertex faces the camera, for where the hair is
    fade_mm: float = 18.0  # the thickness rises from 0 to full over this distance from the scalp's edge
    taper_mm: float = 70.0  # unmeasured hair reaches the person's median thickness this far above the nape
    round_steps: int = 4  # neighbor averaging rounds over the thickness, each fitting round
    fit_rounds: int = 6  # rounds of fitting the grown head to the photos' outlines
    fit_step: float = 0.7  # share of the way to the photo's outline a vertex moves per round
    reach_mm: float = 16.0  # how far along the normal, both ways, a round looks for the hair's edge


def hair_zone(
    vertices_mm: np.ndarray, scalp: np.ndarray, ears: np.ndarray, below_lobe_mm: float = 10.0
) -> np.ndarray:
    """(V,) bool: the part of FLAME's scalp mask that can hold hair. That mask runs down the back of the neck
    to its bottom edge, but hair at the back ends about at the earlobes: the zone stops ``below_lobe_mm``
    below the lowest ear vertex (head frame, +Y up)."""
    lobe = vertices_mm[ears, 1].min()
    return scalp & (vertices_mm[:, 1] > lobe - below_lobe_mm)


def beard_zone(
    vertices_mm: np.ndarray, faces: np.ndarray, masks: dict[str, np.ndarray], under_chin_mm: float = 30.0
) -> np.ndarray:
    """(V,) bool: where a beard can grow. The face below the mouth and in front of the ears (lips left
    out), and the neck up to ``under_chin_mm`` from there: the underside of the chin and the jaw. The rest
    of the neck stays skin."""
    ears = masks["left_ear"] | masks["right_ear"]
    in_front = vertices_mm[:, 2] > vertices_mm[ears, 2].mean()
    below_mouth = vertices_mm[:, 1] < vertices_mm[masks["lips"], 1].mean()
    face = masks["face"] & below_mouth & in_front & ~masks["lips"]
    if not face.any():
        return face
    to_face = dijkstra(_edge_graph(vertices_mm, faces), indices=np.flatnonzero(face), min_only=True)
    return face | (masks["neck"] & in_front & (to_face <= under_chin_mm))


def _edge_graph(vertices_mm: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    """The mesh's edges as a sparse graph weighted by length (mm)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    lengths = np.linalg.norm(vertices_mm[rows] - vertices_mm[cols], axis=1)
    n = len(vertices_mm)
    return sparse.coo_matrix((lengths, (rows, cols)), shape=(n, n)).tocsr()


def hair_thickness(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    scalp: np.ndarray,
    views: list[tuple[np.ndarray, object]],
    settings: HairSettings | None = None,
) -> np.ndarray:
    """(V,) hair thickness in mm per FLAME vertex, 0 off the scalp. ``views`` are (classes, ViewCamera)."""
    cfg = settings or HairSettings()
    n = len(vertices_mm)
    normals = trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals
    ids = np.flatnonzero(scalp)
    steps = np.arange(0.0, cfg.max_mm + cfg.step_mm / 2, cfg.step_mm)
    total, count = np.zeros(n), np.zeros(n)  # thickness measured on the outline
    hair_sum, hair_weight = np.zeros(n), np.zeros(n)  # hair or skin where the vertex faces a camera
    outline = []  # per view: which scalp vertices lie on the head's outline there
    for classes, cam in views:
        base = vertices_mm[ids] @ cam.rotation.T + cam.translation
        facing = (normals[ids] @ cam.rotation.T * -base / np.linalg.norm(base, axis=1, keepdims=True)).sum(1)
        across = np.abs(facing) < cfg.across_view
        run = np.cumprod(
            _hair_at(classes, cam, vertices_mm[ids, None] + normals[ids, None] * steps[None, :, None]), 1
        ).sum(1)
        total[ids[across]] += np.clip(run - 1, 0, None)[across] * cfg.step_mm
        count[ids[across]] += 1
        outline.append(across)
        faces_cam = facing > cfg.facing_view
        hair_sum[ids[faces_cam]] += facing[faces_cam] * _hair_at(classes, cam, vertices_mm[ids[faces_cam]])
        hair_weight[ids[faces_cam]] += facing[faces_cam]

    measured = count > 0
    if not measured.any() or (total[measured] > 0).mean() < 0.2:  # no hair seen: leave the head bald
        return np.zeros(n)
    thick = total / np.maximum(count, 1)
    floor = float(np.median(thick[measured & (thick > 0)]))

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    lengths = np.linalg.norm(vertices_mm[rows] - vertices_mm[cols], axis=1)
    graph = sparse.coo_matrix((lengths, (rows, cols)), shape=(n, n)).tocsr()
    links = graph.copy()
    links.data[:] = 1.0
    average = sparse.diags(1 / np.maximum(links.sum(1).A1, 1)) @ links

    on_scalp = links @ sparse.diags(scalp.astype(float))
    within = sparse.diags(1 / np.maximum(on_scalp.sum(1).A1, 1)) @ on_scalp  # the mean of the scalp neighbors

    def spread(values: np.ndarray, known: np.ndarray, mean=average) -> np.ndarray:
        """Fill the scalp's unknown vertices so that each is the mean of its neighbors (solved exactly, so
        it reaches the whole scalp); the known ones keep their value. Off the scalp it is 0, which pulls
        the values down toward the scalp's edge; with ``mean=within`` the edge pulls nothing."""
        out = np.where(known, values, 0.0)
        free = np.flatnonzero(scalp & ~known)
        if len(free):
            system = sparse.identity(len(free)) - mean[free][:, free]
            out[free] = spsolve(system.tocsc(), mean[free] @ out)
        return out

    edge = np.flatnonzero(~scalp & (links @ scalp.astype(float) > 0))  # off the scalp, next to it
    to_edge = dijkstra(graph, indices=edge, min_only=True) if len(edge) else np.full(n, np.inf)
    # Where no photo measured it, hair is no thinner than the person's median, but only high on the head:
    # toward the nape and behind the ears it runs out, as cut hair does. A full floor down to the edge
    # made the back of the head a box.
    behind = edge[vertices_mm[edge, 2] < np.median(vertices_mm[scalp, 2])]
    to_nape = dijkstra(graph, indices=behind, min_only=True) if len(behind) else np.full(n, np.inf)
    taper = np.clip(to_nape / cfg.taper_mm, 0, 1)
    thickness = np.maximum(spread(thick, measured), floor * taper * taper * (3 - 2 * taper))
    seen = hair_weight > 0
    share = hair_sum / np.maximum(hair_weight, 1e-9)
    # A piece of the scalp that no photo faces has nothing to take its share from (the solve would have no
    # answer there): it counts as hair, as the whole scalp does when no photo faces any of it.
    _, piece = connected_components(links[ids][:, ids], directed=False)
    lost = np.zeros(n, bool)
    lost[ids] = ~np.isin(piece, piece[seen[ids]])
    covered = spread(np.where(lost, 1.0, share), seen | lost, within) if seen.any() else np.ones(n)
    covered = np.where(seen, share, np.where(np.isfinite(covered), covered, 1.0))
    covered = np.clip((covered - 0.3) / 0.4, 0, 1)  # under 30 percent hair: skin; over 70: hair

    fade = np.clip(to_edge / cfg.fade_mm, 0, 1)
    fade = fade * fade * (3 - 2 * fade)  # smoothstep
    thickness = np.where(scalp, thickness * covered * fade, 0.0)

    # Fit the grown head to the photos' outlines. From where each outline vertex now is, look along its
    # normal both ways: the hair's edge in the photo is the outermost hair that has hair right inside it (a
    # lone spike is not the edge). Move the vertex most of the way there, let the vertices between follow,
    # and round. A few rounds: the first measure stops at any gap and undershoots thick or spiky hair.
    reach = np.arange(-cfg.reach_mm, cfg.reach_mm + cfg.step_mm / 2, cfg.step_mm)
    low = floor * taper * taper * (3 - 2 * taper)
    for _ in range(cfg.fit_rounds):
        push, votes = np.zeros(n), np.zeros(n)
        at = vertices_mm[ids] + normals[ids] * thickness[ids, None]
        for (classes, cam), across in zip(views, outline, strict=True):
            hair = _hair_at(classes, cam, at[:, None] + normals[ids, None] * reach[None, :, None])
            solid = hair[:, 1:] & hair[:, :-1]
            last = solid.shape[1] - 1 - np.argmax(solid[:, ::-1], axis=1)
            edge_at = np.where(solid.any(1), reach[1:][last], -cfg.reach_mm)
            push[ids[across]] += edge_at[across]
            votes[ids[across]] += 1
        moved = votes > 0
        fitted = np.clip(thickness + cfg.fit_step * push / np.maximum(votes, 1), 0, cfg.max_mm)
        between = np.maximum(spread(fitted, moved), low) * covered
        thickness = np.where(scalp, np.where(moved, fitted, between) * fade, 0.0)
        for _ in range(cfg.round_steps):  # so no vertex sticks out and no corner stays
            thickness = np.where(scalp, average @ thickness, 0.0)
    return np.clip(thickness, 0, cfg.max_mm)


def _hair_at(classes: np.ndarray, cam, points: np.ndarray) -> np.ndarray:
    """True where ``points`` (..., 3) land on hair in the photo seen through ``cam``."""
    h, w = classes.shape
    cam_pts = points @ cam.rotation.T + cam.translation
    u = cam_pts[..., 0] / cam_pts[..., 2] * cam.focal_px + cam.center_px[0]
    v = cam_pts[..., 1] / cam_pts[..., 2] * cam.focal_px + cam.center_px[1]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (cam_pts[..., 2] > 0)
    return inside & (classes[v.astype(int).clip(0, h - 1), u.astype(int).clip(0, w - 1)] == HAIR)


def grow_hair(vertices_mm: np.ndarray, faces: np.ndarray, thickness_mm: np.ndarray) -> np.ndarray:
    """The head with each vertex moved out along its normal by its hair thickness."""
    normals = trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals
    return vertices_mm + normals * thickness_mm[:, None]
