#!/usr/bin/env python3
"""Write an invented demo output folder to outputs/demo/ (head.glb and the four JSON files).

Python standard library only. The head is an egg with a nose bump, not a real face and not FLAME.
Head frame as in docs/ML_INTERFACE.md: millimeters, +Y up, face toward +Z, +X is the person's left.
Usage: python3 mock/make_demo.py [out_dir]
"""
import json
import math
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = ROOT / "shared" / "contracts"
NU, NV = 96, 72  # columns around and rings top to bottom: (NU + 1) * (NV + 1) = 7081 vertices
CENTER, RADII = (0.0, 30.0, 5.0), (75.0, 105.0, 95.0)


def gauss(x, y, cx, cy, sx, sy):
    return math.exp(-(((x - cx) / sx) ** 2) - ((y - cy) / sy) ** 2)


def nose(x, y):
    """Nose bump, 22 mm high at the tip (y = 22): long slope up to the root, short slope down to the lip."""
    wx = 9.0 + 0.2 * max(0.0, min(33.0, 55.0 - y))
    return 22.0 * gauss(x, y, 0, 22, wx, 26.0 if y > 22 else 9.0)


def face_features(x, y):
    eyes = sum(-5 * gauss(x, y, sx * 30, 50, 12, 7) for sx in (-1, 1))
    root = -9 * gauss(x, y, 0, 54, 10, 4)  # dip at the nose root
    return nose(x, y) + eyes + root + 12 * gauss(x, y, 0, -50, 22, 16) + 4 * gauss(x, y, 0, -2, 16, 4)


def grid_vertex(i, j):
    s, t = -1 + 2 * i / NU, 1 - 2 * j / NV  # denser rows and columns near the face
    th = math.pi * math.copysign(abs(s) ** 1.4, s)  # th = 0 looks toward +Z, the seam is at the back
    ph = (math.pi / 2) * math.copysign(abs(t) ** 1.3, t)
    d = (math.cos(ph) * math.sin(th), math.sin(ph), math.cos(ph) * math.cos(th))
    taper = 1 - 0.18 * max(0.0, -d[1]) ** 1.5  # narrower toward the chin
    x, y, z = (CENTER[0] + RADII[0] * d[0] * taper, CENTER[1] + RADII[1] * d[1], CENTER[2] + RADII[2] * d[2])
    z += max(0.0, d[2]) ** 3 * face_features(x, y)
    return (x, y, z), ((th + math.pi) / (2 * math.pi), (math.pi / 2 - ph) / math.pi)


def build_mesh():
    pos, uv, idx = [], [], []
    for j in range(NV + 1):
        for i in range(NU + 1):
            p, t = grid_vertex(i, j)
            pos.append(p)
            uv.append(t)
    for j in range(NV):
        for i in range(NU):
            a, b = j * (NU + 1) + i, j * (NU + 1) + i + 1
            c, d = a + NU + 1, b + NU + 1
            if j > 0:  # the top row collapses to a pole: a and b coincide
                idx += [a, c, b]
            if j < NV - 1:
                idx += [b, c, d]
    return pos, uv, idx


def weld_key(p):
    return tuple(round(c * 100) for c in p)


def vertex_normals(pos, idx):
    acc = {}
    for f in range(0, len(idx), 3):
        a, b, c = (pos[k] for k in idx[f : f + 3])
        u, v = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        for k in idx[f : f + 3]:
            s = acc.setdefault(weld_key(pos[k]), [0.0, 0.0, 0.0])
            for m in range(3):
                s[m] += n[m]
    out = []
    for p in pos:
        s = acc[weld_key(p)]
        length = math.sqrt(sum(c * c for c in s)) or 1.0
        out.append(tuple(c / length for c in s))
    return out


def check_winding(pos, idx):
    """glTF wants counter-clockwise triangles seen from outside. Normals must point away from the center."""
    outward = total = 0
    for f in range(0, len(idx), 3):
        a, b, c = (pos[k] for k in idx[f : f + 3])
        u, v = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(c * c for c in n) < 1e-9:
            continue
        mid = [(a[k] + b[k] + c[k]) / 3 - CENTER[k] for k in range(3)]
        total += 1
        outward += sum(n[k] * mid[k] for k in range(3)) > 0
    assert outward > 0.99 * total, f"triangle winding is inside out ({outward} of {total} point outward)"


def png(width, height, pixel):
    raw = b"".join(b"\x00" + bytes(c for x in range(width) for c in pixel(x, y)) for y in range(height))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def skin_checker(x, y):
    """Skin tone with a 32 px checker; red line = front center (u 0.5), blue line = equator (v 0.5)."""
    if abs(x - 256) < 2:
        return (200, 40, 40)
    if abs(y - 256) < 2:
        return (40, 70, 200)
    shade = -16 if (x // 32 + y // 32) % 2 else 0
    return (226 + shade, 178 + shade, 146 + shade)


def glb(pos, normals, uv, idx, image):
    blob, views, accessors = bytearray(), [], []

    def view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def accessor(data, ctype, count, kind, target, **extra):
        accessors.append({"bufferView": view(data, target), "componentType": ctype, "count": count, "type": kind, **extra})

    flat = lambda rows: [c for r in rows for c in r]  # noqa: E731
    pos_m = [[c / 1000 for c in p] for p in pos]
    lo, hi = [min(p[k] for p in pos_m) for k in range(3)], [max(p[k] for p in pos_m) for k in range(3)]
    accessor(struct.pack(f"<{3 * len(pos)}f", *flat(pos_m)), 5126, len(pos), "VEC3", 34962, min=lo, max=hi)
    accessor(struct.pack(f"<{3 * len(pos)}f", *flat(normals)), 5126, len(pos), "VEC3", 34962)
    accessor(struct.pack(f"<{2 * len(pos)}f", *flat(uv)), 5126, len(pos), "VEC2", 34962)
    accessor(struct.pack(f"<{len(idx)}I", *idx), 5125, len(idx), "SCALAR", 34963)
    doc = {
        "asset": {"version": "2.0", "generator": "NoseMe mock/make_demo.py (invented head)"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "demo_head"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.85}}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 10497, "wrapT": 33071}],
        "images": [{"bufferView": view(image), "mimeType": "image/png"}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def landmarks_json(pos):
    def nearest(x, y, z=None):  # z None: on the front, nearest in x and y
        cost = lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2 + ((p[2] - z) ** 2 if z is not None else (p[2] < 40) * 1e9)  # noqa: E731
        return min(range(len(pos)), key=lambda i: cost(pos[i]))

    targets = {"glabella": (0, 62), "nasion": (0, 52), "rhinion": (0, 38), "supratip": (0, 26), "columella": (0, 14),
               "subnasale": (0, 10), "alar_left": (17, 16), "alar_right": (-17, 16), "alar_crease_left": (15, 14),
               "alar_crease_right": (-15, 14), "labrale_superius": (0, -2), "pogonion": (0, -48),
               "endocanthion_left": (16, 50), "endocanthion_right": (-16, 50),
               "tragion_left": (72, 30, 0), "tragion_right": (-72, 30, 0)}
    found = {name: nearest(*t) for name, t in targets.items()}
    tip = [i for i, p in enumerate(pos) if abs(p[0]) < 0.5 and 12 < p[1] < 34 and p[2] > 40]
    found["pronasale"] = max(tip, key=lambda i: pos[i][2])  # the most projecting centerline vertex
    return {"version": "1.0", "units": "mm", "points": {n: {"index": i, "position": [round(c, 3) for c in pos[i]]} for n, i in found.items()}}


def tools_json(pos, subnasale):
    def make(tid, tr, en, level, lo, hi, view, region, direction, unit="mm", step=0.1):
        weights = {}
        for i, (x, y, z) in enumerate(pos):
            w = max(gauss(x, y, cx, cy, sx, sy) for cx, cy, sx, sy in region) if z > 40 else 0.0
            if w >= 0.02:
                weights[i] = w
        idx = list(weights)
        tool = {"id": tid, "label": {"tr": tr, "en": en}, "level": level, "unit": unit, "min": lo, "max": hi, "step": step,
                "default": 0, "reference_view": view, "symmetric": True, "kind": "rotate" if direction == "rotate" else "displace",
                "indices": idx, "weights": [round(weights[i], 4) for i in idx]}
        if direction == "rotate":  # +deg lifts the tip: turn about -X through the base of the columella
            tool.update(pivot=[round(c, 3) for c in subnasale], axis=[-1, 0, 0])
        elif direction == "z":  # positive = toward +Z
            tool["vectors"] = [[0, 0, 1] for _ in idx]
        else:  # width: each side moves value / 2 outward, smoothly through the centerline
            tool["vectors"] = [[round(0.5 * max(-1.0, min(1.0, pos[i][0] / 6)), 4), 0, 0] for i in idx]
        return tool

    tools = [
        make("dorsal_hump", "Burun sırtı kemeri", "Dorsal hump", "core", -4, 2, "right90", [(0, 40, 6, 9)], "z"),
        make("tip_projection", "Burun ucu çıkıklığı", "Tip projection", "core", -4, 4, "right90", [(0, 22, 8, 7)], "z"),
        make("tip_rotation", "Burun ucu kalkıklığı", "Tip rotation", "core", -15, 15, "right90", [(0, 24, 9, 9)], "rotate", "deg", 0.5),
        make("tip_width", "Burun ucu genişliği", "Tip width", "core", -3, 1, "front", [(0, 22, 13, 6)], "x"),
        make("alar_base_width", "Kanat tabanı genişliği", "Alar base width", "core", -4, 2, "below", [(16, 14, 6, 6), (-16, 14, 6, 6)], "x"),
        make("dorsum_width", "Burun sırtı genişliği", "Dorsum width", "core", -2, 2, "front", [(0, 40, 10, 10)], "x"),
        make("radix_height", "Burun kökü", "Radix height", "extra", -3, 3, "right90", [(0, 52, 8, 6)], "z"),
    ]
    return {"version": "1.0", "units": {"length": "mm", "angle": "deg"}, "mesh": {"file": "head.glb", "vertex_count": len(pos)}, "tools": tools}


def report_json():
    stages = [("qc", 600), ("landmarks", 900), ("fit", 17800), ("nose", 8200), ("texture", 9100), ("tools", 2400), ("export", 2250)]
    return {
        "version": "1.0", "ok": True, "total_ms": sum(ms for _, ms in stages),
        "stages": [{"id": s, "ms": ms} for s, ms in stages],
        "warnings": [
            {"code": "blurry", "severity": "warning", "view": "front", "message": "Fotoğraf bulanık. Daha net bir fotoğraf sonucu iyileştirir."},
            {"code": "swapped_sides", "severity": "info", "message": "Sağ ve sol çapraz fotoğraflar yer değiştirmiş. Düzelttik."},
        ],
        "inputs": {"views_used": ["front", "right45", "left45"], "video_frames_used": 0},
        "versions": {"noseme_ml": "demo", "head_model": "invented demo head, not a real face"},
    }


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    pos, uv, idx = build_mesh()
    check_winding(pos, idx)
    landmarks = landmarks_json(pos)
    docs = {
        "landmarks.json": landmarks,
        "tools.json": tools_json(pos, pos[landmarks["points"]["subnasale"]["index"]]),
        "views.json": json.loads((CONTRACTS / "fixtures" / "views_example.json").read_text()),
        "report.json": report_json(),
    }
    (out / "head.glb").write_bytes(glb(pos, vertex_normals(pos, idx), uv, idx, png(512, 512, skin_checker)))
    for name, doc in docs.items():
        (out / name).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        print("jsonschema is not installed: schema check skipped")
    else:
        for name, doc in docs.items():
            schema = json.loads((CONTRACTS / f"{name.split('.')[0]}.schema.json").read_text())
            Draft202012Validator(schema).validate(doc)
        print("schema check passed:", ", ".join(docs))
    print(f"wrote {out} ({len(pos)} vertices, {len(idx) // 3} triangles, {len(docs['tools.json']['tools'])} tools)")


if __name__ == "__main__":
    main()
