# Mock preview

A throwaway page that shows the ML output before the web app exists. A dev tool for the ML team, not the
product. Plain static files: no build step, no `npm install`. Three.js 0.187.0 comes from the jsDelivr CDN
(import map in `index.html`), so the first load needs internet. Your files are read in the browser and never
uploaded.

## Run

```
python3 mock/make_demo.py                  # invented demo head -> outputs/demo/ (gitignored)
python3 -m http.server -d . 8765           # from the repo root; pick another port if 8765 is busy
```

Open `http://localhost:8765/mock/`, press "Choose Files", pick the folder (`outputs/demo/` or a real
output folder) and confirm the upload prompt. The folder needs `head.glb` and `tools.json`; `landmarks.json`,
`views.json` and `report.json` are optional and the page says what is missing.

## Controls

| Control | What it does |
|---|---|
| Two viewports | Left is the unedited head, right has the tools applied. One camera drives both: drag to orbit, wheel to zoom, right drag to pan. |
| Views | The 6 cameras of `views.json` (JSON is mm, the scene is meters, so positions are divided by 1000). |
| Color by weights | Heat map of one tool's `weights` on both heads: gray is outside the tool, blue is 0, red is 1. Back to "none" shows the texture. |
| Landmarks | Yellow dots at the `landmarks.json` vertices, before and after (read by `index`). |
| Tool sliders | Built from `tools.json` (label, unit, min, max, step). Tooltip shows id, level, reference view and kind. `*` marks extra tools. |
| Reset all | Every slider back to its `default`. |
| Measurements | The five formulas of `docs/ML_INTERFACE.md` section 6, before and after. |
| Report | Stage times, warnings and versions from `report.json`. |

## Files

- `apply_tools.mjs`: `applyTools(basePositionsMm, tools, values)` per `docs/ML_INTERFACE.md` section 4. It
  has no dependencies, so TM can copy it. Also `computeNormals` and `weldGroups`, which the page uses to
  recompute normals after every change (vertices at the same position share a normal, so UV seams do not show).
- `apply_tools.test.mjs`: tests against `shared/contracts/fixtures/tools_example.json` and
  `landmarks_example.json`. Run `node --test` from the repo root. On Node 24 `node --test mock/` does not
  work, use `node --test` or `node --test "mock/*.test.mjs"`.
- `make_demo.py`: Python standard library only. An invented egg-shaped head with a nose bump, UVs and a
  checker texture (red line is the front center, blue line is the equator). Checks its JSON against
  `shared/contracts/*.schema.json` when `jsonschema` is installed. No real face and no FLAME data.
