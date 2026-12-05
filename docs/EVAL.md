# Eval numbers

One row per tagged run of `scripts/eval.py --set synth`. Numbers only. Every ML change says here what it did to
them (RULES.md section 7). The scenes are real FLAME heads at the landmark level: 100 random shape components,
pixel noise 1.5 px, 26 mm lens, 400 mm away, head `i` fixed by `(seed, i)`. The full numbers of a run are in
`runs/eval/<tag>/report.json` (local). The set on real photos (`--set dev`) is not built yet.

Each number cell is `mean / median / p95`, over all vertices of all heads, in mm. The fitted head and the true
head are compared in the contract head frame (`docs/ML_INTERFACE.md` section 1), the frame the product delivers.

| Column | Meaning |
|---|---|
| `tag`, `seed` | Name of the run (`--tag`), and the seed of the heads (`--seed`) |
| `fitter` | Who made the heads: `mean` is the FLAME mean head (shape 0), whatever the photos show; `fitter` is `noseme_ml.fit.Fitter` |
| `views` | Photos per head: 3 is front, right45, left45; 5 adds right90 and left90 (`--with-profiles`) |
| `heads (failed)` | Heads scored, and scenes the fitter refused (not in the numbers) |
| `face`, `nose` | Vertex error over the FLAME `face` or `nose` region |
| `rigid` | After a rotation and shift fitted on the `face` region, no scale: what is left of the shape |
| `none` | Without any alignment: shape, frame and size together |
| `pronasale`, `tip projection`, `alar width` | Error of the nose tip position (3D distance), of the tip projection (tip minus alar crease midpoint along Z) and of the distance between the alar creases, all `rigid` |
| `true scale` | The same errors after the fitter's size factor is taken out (a scene head has size 1.0), so the size error of the iris reading is left out. All other columns are as the fitter delivers. |
| `scale` | The size factor the fitter applied (from the iris), 1.0 for `mean` |
| `fit s` | Wall time of `fit` per head, in seconds, without the warmup fit |

| tag | fitter | views | seed | heads (failed) | face rigid | nose rigid | face none | nose none | pronasale rigid | tip projection rigid | alar width rigid | face rigid, true scale | nose rigid, true scale | face none, true scale | nose none, true scale | scale | fit s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean-head | mean | 3 | 0 | 50 (0) | 2.94 / 2.55 / 6.21 | 2.89 / 2.69 / 5.32 | 4.63 / 3.99 / 10.12 | 5.02 / 4.54 / 10.51 | 3.63 / 3.42 / 6.25 | 2.22 / 1.90 / 5.04 | 2.12 / 1.81 / 5.38 | 2.94 / 2.55 / 6.21 | 2.89 / 2.69 / 5.32 | 4.63 / 3.99 / 10.12 | 5.02 / 4.54 / 10.51 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 |
| fitter-94 | fitter | 3 | 0 | 50 (0) | 0.63 / 0.53 / 1.46 | 0.42 / 0.38 / 0.85 | 1.55 / 1.39 / 3.46 | 1.64 / 1.48 / 3.56 | 0.47 / 0.45 / 1.02 | 0.38 / 0.33 / 0.89 | 0.38 / 0.33 / 0.75 | 0.54 / 0.44 / 1.32 | 0.38 / 0.34 / 0.81 | 1.42 / 1.26 / 3.06 | 1.52 / 1.36 / 3.24 | 1.002 / 1.003 / 1.020 | 0.243 / 0.239 / 0.267 |
| fitter-94-profiles | fitter | 5 | 0 | 50 (0) | 0.63 / 0.53 / 1.44 | 0.41 / 0.38 / 0.82 | 1.34 / 1.21 / 2.85 | 1.43 / 1.29 / 2.97 | 0.48 / 0.46 / 0.96 | 0.38 / 0.33 / 0.95 | 0.38 / 0.33 / 0.82 | 0.49 / 0.40 / 1.13 | 0.34 / 0.31 / 0.71 | 1.16 / 1.08 / 2.27 | 1.26 / 1.18 / 2.42 | 1.001 / 1.001 / 1.018 | 0.214 / 0.212 / 0.231 |
