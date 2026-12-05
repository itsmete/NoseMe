#!/usr/bin/env python3
"""Turn the FLAME template head into a smooth, dense JSON mesh for the design drafts.

The FLAME template is an average head, not a real person, so drafts and screenshots may show it
(RULES.md section 5). It is licensed: the output goes to outputs/design/ (gitignored), never to git.
Loop subdivision (2 levels by default) turns 5k vertices into about 80k; region masks follow along.
Usage, from the repo root: python3 web/design/drafts/make_flame_head.py [repo_with_assets] [levels]
PLACEHOLDER for the design drafts only. The product uses head.glb from the ML side as is: its tool
indices point at those vertices, so never subdivide in the web app (docs/ML_INTERFACE.md section 1).
Needs numpy only to read FLAME_masks.pkl (use the repo's .venv).
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSETS = Path(sys.argv[1]) / "assets" if len(sys.argv) > 1 else ROOT / "assets"
LEVELS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = ROOT / "outputs" / "design" / "flame_head.json"
MASKS = ("nose", "lips", "scalp", "left_eyeball", "right_eyeball", "left_eye_region", "right_eye_region",
         "forehead", "left_ear", "right_ear", "neck")


def loop_subdivide(verts, faces, masks, uvs=None, uv_faces=None):
    """One level of Loop subdivision with boundary rules. Masks keep edge points whose ends are both in."""
    edge_opp, nbrs = {}, [set() for _ in verts]
    for a, b, c in faces:
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            edge_opp.setdefault((min(u, v), max(u, v)), []).append(w)
            nbrs[u].add(v)
            nbrs[v].add(u)
    boundary_nbrs = [[] for _ in verts]
    for (u, v), opp in edge_opp.items():
        if len(opp) == 1:
            boundary_nbrs[u].append(v)
            boundary_nbrs[v].append(u)
    new_verts = []
    for i, p in enumerate(verts):
        if boundary_nbrs[i]:
            b = boundary_nbrs[i][:2]
            q = list(p)
            if len(b) == 2:
                q = [0.75 * p[k] + 0.125 * sum(verts[j][k] for j in b) for k in range(3)]
        else:
            n = len(nbrs[i])
            beta = 3 / 16 if n == 3 else 3 / (8 * n)
            q = [(1 - n * beta) * p[k] + beta * sum(verts[j][k] for j in nbrs[i]) for k in range(3)]
        new_verts.append(q)
    edge_index = {}
    for (u, v), opp in edge_opp.items():
        if len(opp) == 2:
            c, d = opp
            q = [0.375 * (verts[u][k] + verts[v][k]) + 0.125 * (verts[c][k] + verts[d][k]) for k in range(3)]
        else:
            q = [0.5 * (verts[u][k] + verts[v][k]) for k in range(3)]
        edge_index[(u, v)] = len(new_verts)
        new_verts.append(q)
        for m in masks.values():
            if u in m and v in m:
                m.add(edge_index[(u, v)])
    def e(u, v):
        return edge_index[(min(u, v), max(u, v))]
    new_faces = []
    for a, b, c in faces:
        ab, bc, ca = e(a, b), e(b, c), e(c, a)
        new_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    if uvs is None:
        return new_verts, new_faces
    # UVs per face corner: edge midpoints keyed by UV index pairs, so seams stay apart.
    new_uvs, uv_edge, new_uv_faces = list(uvs), {}, []
    def ue(u, v):
        key = (min(u, v), max(u, v))
        if key not in uv_edge:
            uv_edge[key] = len(new_uvs)
            new_uvs.append([(uvs[u][k] + uvs[v][k]) / 2 for k in range(2)])
        return uv_edge[key]
    for a, b, c in uv_faces:
        ab, bc, ca = ue(a, b), ue(b, c), ue(c, a)
        new_uv_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return new_verts, new_faces, new_uvs, new_uv_faces


def bake_albedo(verts, faces, uvs, uv_faces):
    """Sample outputs/design/flame_albedo_mean.png (FLAME texture space mean, CC BY-NC-SA 4.0) per vertex."""
    png = OUT.parent / "flame_albedo_mean.png"
    if not png.exists():
        return None
    from PIL import Image
    img = Image.open(png).convert("RGB")
    w, h = img.size
    px = img.load()
    vert_uv = [None] * len(verts)
    for f, uf in zip(faces, uv_faces, strict=True):
        for v, t in zip(f, uf, strict=True):
            if vert_uv[v] is None:
                vert_uv[v] = uvs[t]
    def sample(u, v):  # bilinear, v up
        x, y = min(max(u, 0), 1) * (w - 1), (1 - min(max(v, 0), 1)) * (h - 1)
        x0, y0 = int(x), int(y)
        x1, y1, fx, fy = min(x0 + 1, w - 1), min(y0 + 1, h - 1), x - x0, y - y0
        c = [px[x0, y0], px[x1, y0], px[x0, y1], px[x1, y1]]
        def lerp2(k):
            return (c[0][k] * (1 - fx) + c[1][k] * fx) * (1 - fy) + (c[2][k] * (1 - fx) + c[3][k] * fx) * fy
        return [round(lerp2(k)) for k in range(3)]
    out = []
    for uv in vert_uv:
        out += sample(*uv) if uv else [200, 170, 150]
    return out


def main():
    verts, faces, uvs, uv_faces = [], [], [], []
    for line in (ASSETS / "flame" / "head_template.obj").open():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(p) * 1000 for p in parts[1:4]])  # meters to mm
        elif parts[0] == "vt":
            uvs.append([float(p) for p in parts[1:3]])
        elif parts[0] == "f":
            faces.append(tuple(int(p.split("/")[0]) - 1 for p in parts[1:4]))
            uv_faces.append(tuple(int(p.split("/")[1]) - 1 for p in parts[1:4]))
    with (ASSETS / "flame" / "FLAME_masks.pkl").open("rb") as f:
        raw = pickle.load(f, encoding="latin1")
    masks = {k: {int(i) for i in raw[k]} for k in MASKS}
    for _ in range(LEVELS):
        verts, faces, uvs, uv_faces = loop_subdivide(verts, faces, masks, uvs, uv_faces)
    out = {"positions_mm": [round(c, 3) for p in verts for c in p],
           "faces": [i for f in faces for i in f],
           "masks": {k: sorted(v) for k, v in masks.items()}}
    albedo = bake_albedo(verts, faces, uvs, uv_faces)
    if albedo:
        out["albedo"] = albedo
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{OUT}: {len(verts)} vertices, {len(faces)} faces, {LEVELS} subdivision levels")


if __name__ == "__main__":
    main()
