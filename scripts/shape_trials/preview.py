"""A local HTML page of the eval heads (synthetic FLAME only): truth, then each method with its error heatmap.

Usage: preview.py EVAL.npz OUT.html [methods, default all] [--heads 0,1,2]
Reads the ``--save`` file of ``eval_shapes.py``. Front and right profile renders, error after the same rigid
alignment on the face as the metrics, 0 mm white to 5 mm red, on the face region only.
Images are inlined, so the page is one file.
"""

import base64
import io
import sys

import numpy as np
from PIL import Image

from noseme_ml.eval.harness import load_world, score
from noseme_ml.eval.metrics import aligned
from noseme_ml.learn.render import draw

SIZE = (360, 420)
VIEWS = {"front": (0.0, 0.0, 1.0), "profile": (-1.0, 0.0, 0.0)}  # where the camera stands, head frame


def camera(direction, center, distance=330.0):
    forward = -np.asarray(direction) / np.linalg.norm(direction)
    down = np.array([0.0, -1.0, 0.0])
    right = np.cross(down, forward)
    rot = np.stack([right, down, forward])
    return rot, np.array([0.0, 0.0, distance]) - rot @ center


def heat(err_mm: np.ndarray) -> np.ndarray:
    t = np.clip(err_mm / 5.0, 0, 1)[:, None]
    return (1 - t) * np.array([0.93, 0.93, 0.95]) + t * np.array([0.85, 0.1, 0.1])


def png(image: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = dict(np.load(args[0]))
    methods = args[2].split(",") if len(args) > 2 else [k for k in data if k != "truth"]
    picks = (
        [int(i) for i in sys.argv[sys.argv.index("--heads") + 1].split(",")]
        if "--heads" in sys.argv
        else [0, 1, 2, 3]
    )
    world = load_world("cuda")
    faces, face, nose = world.model.flame.faces, world.regions["face"], world.regions["nose"]
    truth = data["truth"]
    rows = []
    for name in methods:
        s = score(data[name], truth, world)["rigid"]
        rows.append(
            f"<tr><td>{name}</td>"
            + "".join(f"<td>{s[k].mean:.2f}</td>" for k in ("face", "nose", "tip_projection", "pronasale"))
            + "</tr>"
        )
    rng = np.random.default_rng(0)
    cards = []
    for i in picks:
        cells = []
        center = truth[i][face].mean(0)
        for label in ["truth", *methods]:
            if label == "truth":
                verts, color, note = truth[i], np.full((len(truth[i]), 3), [0.78, 0.66, 0.6]), ""
            else:
                verts = aligned(data[label][i : i + 1], truth[i : i + 1], "rigid", face)[0]
                err = np.linalg.norm(verts - truth[i], axis=1)
                color = np.full((len(verts), 3), 0.7)  # outside the face: not scored, plain grey
                color[face] = heat(err[face])
                note = f"face {err[face].mean():.2f} / nose {err[nose].mean():.2f} mm"
            imgs = "".join(
                f'<img src="{png(draw(verts, faces, color, *camera(d, center), np.random.default_rng(1), SIZE))}">'  # noqa: E501
                for d in VIEWS.values()
            )
            cells.append(f"<div class=cell><b>{label}</b><span>{note}</span>{imgs}</div>")
        cards.append(f"<h3>head {i}</h3><div class=row>{''.join(cells)}</div>")
    del rng
    html = f"""<!doctype html><meta charset=utf-8><title>Shape trials #438</title>
<style>body{{font:14px system-ui;margin:16px;background:#fafafa;color:#222}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}td:first-child{{text-align:left}}
.row{{display:flex;gap:8px;overflow-x:auto}}.cell{{display:flex;flex-direction:column;align-items:center}}
.cell img{{width:180px;background:#fff}}.cell span{{font-size:12px;color:#555;height:16px}}</style>
<h2>Shape trials #438: synthetic FLAME heads only (EVAL.md seed 0)</h2>
<p>Mean error in mm over {len(truth)} heads, rigid alignment on the face.
Heatmap on the scored face region: 0 mm white, 5 mm red; grey is not scored.</p>
<table><tr><th>method</th><th>face</th><th>nose</th><th>tip projection</th><th>pronasale</th></tr>
{"".join(rows)}</table>
{"".join(cards)}"""
    with open(args[1], "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", args[1])


if __name__ == "__main__":
    main()
