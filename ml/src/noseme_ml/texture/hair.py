"""Hair volume: push the scalp out to where the photos still show hair.

FLAME is a bald head. Two things are read from the photos (segmenter class HAIR):

- **How thick.** For every scalp vertex near the head's outline in a photo, step outward along its normal
  (``step_mm`` at a time) and count how far the photo still shows hair there. Only vertices whose normal runs
  nearly across the view ray count: there a step outward moves across the outline in the photo.
- **Where.** A scalp vertex that faces a camera is covered when the photo shows hair where it lands.

Between the measured spots each vertex takes the mean of its neighbors (solved exactly), and never much
less than the measured hair near it over the head (same side, same height): the crown, which no photo sees
edge-on, stays round, and a short back is not swollen by a long top. Toward the nape that floor runs out,
as cut hair does. Then the grown head is fitted to the photos' outlines in a few rounds, since the first
measure stops at any gap in the hair. The thickness fades to zero toward the edge of the scalp (sooner at
the lower edge, where hair hangs) and wherever the photos show skin, so the face is never moved.
``grow_hair`` moves the vertices: out, and near the edges down or up, as hair falls, and never past the
person's outline in any photo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve

from noseme_ml.texture.segment import BACKGROUND, HAIR

FRONT_FACING = 0.5  # an edge vertex whose normal points this much forward (+Z) is on the front hairline


@dataclass(frozen=True)
class HairSettings:
    step_mm: float = 2.0
    max_mm: float = 55.0  # thicker than this is a hat or a bad mask
    across_view: float = 0.35  # |cos| between normal and view ray below which a vertex is on the outline
    facing_view: float = 0.3  # cos above which a vertex faces the camera, for where the hair is
    fade_mm: float = 9.0  # the thickness rises from 0 to full over this distance from the scalp's edge
    taper_mm: float = 35.0  # unmeasured hair reaches the person's median thickness this far above the nape
    round_steps: int = 4  # neighbor averaging rounds over the thickness, each fitting round
    fit_rounds: int = 6  # rounds of fitting the grown head to the photos' outlines
    fit_step: float = 0.7  # share of the way to the photo's outline a vertex moves per round
    near_mm: float = 22.0  # an unmeasured spot looks at the measured hair about this near (over the head)
    near_share: float = 0.85  # and is at least this share of its thickness
    edge_free: float = 0.5  # how little the skin below the lower edge pulls the hair in (1: not at all)
    low_fade_mm: float = 5.0  # the same rise from the lower edge (temples, ears, nape): hair hangs there
    fall_band_mm: float = 22.0  # hair this close to its lower edge hangs down past it
    droop: float = 0.9  # by this share of its thickness, right at the edge
    max_drop_mm: float = 14.0  # and never further
    lift_band_mm: float = 28.0  # hair this close to the front hairline stands up from it
    lift: float = 1.0  # turned this far (radians) from straight out toward up, right at the hairline
    reach_mm: float = 16.0  # how far along the normal, both ways, a round looks for the hair's edge
    ceiling_mm: float = 1.0  # a grown vertex may land this far off the person in a photo, no further
    ceiling_rounds: int = 8  # rounds in which the neighbors of a vertex held back follow it


def hair_zone(
    vertices_mm: np.ndarray, scalp: np.ndarray, ears: np.ndarray, below_lobe_mm: float = 10.0
) -> np.ndarray:
    """(V,) bool: the part of FLAME's scalp mask that can hold hair. That mask runs down the back of the neck
    to its bottom edge, but hair at the back ends about at the earlobes: the zone stops ``below_lobe_mm``
    below the lowest ear vertex (head frame, +Y up)."""
    lobe = vertices_mm[ears, 1].min()
    return scalp & (vertices_mm[:, 1] > lobe - below_lobe_mm)


def beard_zone(
    vertices_mm: np.ndarray, faces: np.ndarray, masks: dict[str, np.ndarray], under_chin_mm: float = 15.0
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
    """The mesh's edges as a sparse graph weighted by length (mm). Each edge once: an edge between two
    faces listed twice would be summed to twice its length."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges = np.unique(edges, axis=0)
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

    graph = _edge_graph(vertices_mm, faces)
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
    # Where no photo measured it, hair is no thinner than the hair measured near it, but only high up:
    # toward the nape and behind the ears it runs out, as cut hair does. A full floor down to the edge
    # made the back of the head a box.
    behind = edge[vertices_mm[edge, 2] < np.median(vertices_mm[scalp, 2])]
    to_nape = dijkstra(graph, indices=behind, min_only=True) if len(behind) else np.full(n, np.inf)
    taper = np.clip(to_nape / cfg.taper_mm, 0, 1)
    taper = taper * taper * (3 - 2 * taper)
    # Geodesic weights between scalp vertices: an unmeasured spot is no thinner than the measured hair near
    # it, on its own side and at its own height. The person's median would swell a short back and sides
    # with the volume of a long top.
    nearness = np.exp(-((dijkstra(graph[ids][:, ids]) / cfg.near_mm) ** 2))

    def nearby(values: np.ndarray, known: np.ndarray) -> np.ndarray:
        weights = nearness[:, known[ids]]
        out = np.zeros(n)
        out[ids] = weights @ values[ids][known[ids]] / np.maximum(weights.sum(1), 1e-9)
        return cfg.near_share * out * taper

    thickness = np.maximum(spread(thick, measured), nearby(thick, measured))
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

    front = normals[edge, 2] >= FRONT_FACING  # the edge on the forehead; off it hair hangs: thick sooner
    to_low = dijkstra(graph, indices=edge[~front], min_only=True) if (~front).any() else np.full(n, np.inf)
    to_front = dijkstra(graph, indices=edge[front], min_only=True) if front.any() else np.full(n, np.inf)
    fade = np.clip(np.minimum(to_front / cfg.fade_mm, to_low / cfg.low_fade_mm), 0, 1)
    fade = fade * fade * (3 - 2 * fade)  # smoothstep
    thickness = np.where(scalp, thickness * covered * fade, 0.0)

    # Fit the grown head to the photos' outlines. From where each outline vertex now is, look along its
    # normal both ways: the hair's edge in the photo is the outermost hair that has hair right inside it (a
    # lone spike is not the edge). Move the vertex most of the way there, let the vertices between follow,
    # and round. A few rounds: the first measure stops at any gap and undershoots thick or spiky hair.
    reach = np.arange(-cfg.reach_mm, cfg.reach_mm + cfg.step_mm / 2, cfg.step_mm)
    # Rounding: each vertex toward the mean of its neighbors. Near the lower edge only of those with hair:
    # the skin below must not pull the hair in, or its side becomes a slope with an underside.
    hangs = cfg.edge_free * (to_low < to_front)
    rounding = sparse.diags(hangs) @ within + sparse.diags(1 - hangs) @ average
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
        low = nearby(fitted, moved) if moved.any() else 0.0
        between = np.maximum(spread(fitted, moved), low) * covered
        # On the temples an outline vertex takes the outline's thickness only as far as the photos that
        # face it show hair there: from the side the hair behind a bare temple stands out past it, and the
        # temple grew into a bump that the front photo paints as skin. Behind the ears and on top the
        # photos see the scalp too much from the side for that share, and it cut bare or dark patches.
        temple = (normals[:, 2] > 0) & (np.abs(normals[:, 0]) > 0.5)
        own = np.where(temple, covered, 1.0)
        thickness = np.where(scalp, np.where(moved, fitted * own, between) * fade, 0.0)
        for _ in range(cfg.round_steps):  # so no vertex sticks out and no corner stays
            thickness = np.where(scalp, rounding @ thickness, 0.0)
        thickness = thickness * np.where(to_low < to_front, fade, 1.0)
    return np.clip(thickness, 0, cfg.max_mm)


def _hair_at(classes: np.ndarray, cam, points: np.ndarray) -> np.ndarray:
    """True where ``points`` (..., 3) land on hair in the photo seen through ``cam``."""
    h, w = classes.shape
    cam_pts = points @ cam.rotation.T + cam.translation
    u = cam_pts[..., 0] / cam_pts[..., 2] * cam.focal_px + cam.center_px[0]
    v = cam_pts[..., 1] / cam_pts[..., 2] * cam.focal_px + cam.center_px[1]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (cam_pts[..., 2] > 0)
    return inside & (classes[v.astype(int).clip(0, h - 1), u.astype(int).clip(0, w - 1)] == HAIR)


def grow_hair(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    thickness_mm: np.ndarray,
    views: list[tuple[np.ndarray, object]] | None = None,
    settings: HairSettings | None = None,
) -> np.ndarray:
    """The head with each vertex moved out along its normal by its hair thickness. With the photos
    (``views``, as for ``hair_thickness``) the hair also falls: straight out to the very edge it would be
    a cap with an underside, a mushroom.

    - Near its lower edge (temples, above the ears, the nape) hair hangs: each vertex also moves down, by
      ``droop`` of its thickness right at the edge, less higher up. The surface then drops past the edge
      like a curtain and closes onto the skin behind it, out of sight from eye level.
    - Near the front hairline hair stands up: there the move turns from straight out toward up, so no brim
      hangs over the forehead.

    Each vertex goes only as far as every photo that can see it still shows hair where it lands, so no
    curtain grows over skin. Vertices without hair never move."""
    cfg = settings or HairSettings()
    normals = np.asarray(trimesh.Trimesh(vertices_mm, faces, process=False).vertex_normals)
    grown = vertices_mm + normals * thickness_mm[:, None]
    haired = thickness_mm > 0.5
    if views is None or not haired.any():
        return grown
    graph = _edge_graph(vertices_mm, faces)
    links = graph.copy()
    links.data[:] = 1.0
    edge = np.flatnonzero(~haired & (links @ haired.astype(float) > 0))
    front = normals[edge, 2] >= FRONT_FACING

    def near(ids: np.ndarray, band_mm: float) -> np.ndarray:  # 1 at these edge vertices, 0 a band away
        if len(ids) == 0:
            return np.zeros(len(vertices_mm))
        x = np.clip(1 - dijkstra(graph, indices=ids, min_only=True) / band_mm, 0, 1)
        return x * x * (3 - 2 * x)

    hang = near(edge[~front], cfg.fall_band_mm)
    drop = np.minimum(cfg.droop * thickness_mm, cfg.max_drop_mm) * hang
    turn = cfg.lift * near(edge[front], cfg.lift_band_mm)
    up = np.array([0.0, 1.0, 0.0]) - normals * normals[:, 1:2]
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
    lifted = thickness_mm[:, None] * ((np.cos(turn) - 1)[:, None] * normals + np.sin(turn)[:, None] * up)
    fall = np.where(haired[:, None], lifted - drop[:, None] * np.array([0.0, 1.0, 0.0]), 0.0)

    ids = np.flatnonzero(haired & (np.linalg.norm(fall, axis=1) > 0.5))
    share = np.ones(len(vertices_mm))
    shares = np.linspace(1.0, 0.0, 6)
    allowed = np.ones((len(ids), len(shares)), bool)
    at = grown[ids, None] + shares[None, :, None] * fall[ids, None]
    for classes, cam in views:
        base = grown[ids] @ cam.rotation.T + cam.translation
        facing = (normals[ids] @ cam.rotation.T * -base / np.linalg.norm(base, axis=1, keepdims=True)).sum(1)
        allowed &= _hair_at(classes, cam, at) | (facing < -0.1)[:, None]  # the far side is not seen
    allowed[:, -1] = True
    share[ids] = shares[np.argmax(allowed, axis=1)]
    average = sparse.diags(1 / np.maximum(links.sum(1).A1, 1)) @ links
    for _ in range(2):  # no vertex falls alone, and none further than the photos allow
        share = np.minimum(share, average @ share + 0.2)
    grown = grown + share[:, None] * fall

    # The photos' outlines are a ceiling. A vertex of the grown head that lands on a photo's background
    # makes the head wider there than the person is, whichever side of the head it is on. Each such vertex
    # comes back toward the skull until every photo shows the person where it lands, and its neighbors
    # follow, so no step is left around it.
    ids = np.flatnonzero(haired)
    move = grown[ids] - vertices_mm[ids]
    shares = np.linspace(0.0, 1.0, 26)
    at = vertices_mm[ids, None] + shares[None, :, None] * move[:, None]
    inside = np.ones((len(ids), len(shares)), bool)
    for classes, cam in views:
        inside &= _off_person_mm(classes, cam, at) <= cfg.ceiling_mm
    kept = np.ones(len(vertices_mm))
    kept[ids] = shares[np.cumprod(inside, axis=1).sum(1).clip(1) - 1] * inside[:, 0]
    ceiling = kept.copy()
    for _ in range(cfg.ceiling_rounds):  # rounded under the ceiling: a held vertex leaves a slope, not a pit
        kept = np.minimum(ceiling, (kept + average @ kept) / 2)
    return vertices_mm + kept[:, None] * (grown - vertices_mm)


def _off_person_mm(classes: np.ndarray, cam, points: np.ndarray) -> np.ndarray:
    """How far (mm, at their own depth) ``points`` (..., 3) land off the person in the photo seen through
    ``cam``: 0 on hair, skin, clothes or an accessory, and outside the frame, where the photo says nothing."""
    h, w = classes.shape
    k = max(1, max(h, w) // 512)  # the class map is no finer than this
    off_px = distance_transform_edt(classes[::k, ::k] == BACKGROUND) * k
    cam_pts = points @ cam.rotation.T + cam.translation
    depth = np.maximum(cam_pts[..., 2], 1e-6)
    u = cam_pts[..., 0] / depth * cam.focal_px + cam.center_px[0]
    v = cam_pts[..., 1] / depth * cam.focal_px + cam.center_px[1]
    in_frame = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (cam_pts[..., 2] > 0)
    off = off_px[v.astype(int).clip(0, h - 1) // k, u.astype(int).clip(0, w - 1) // k]
    return np.where(in_frame, off * depth / cam.focal_px, 0.0)
