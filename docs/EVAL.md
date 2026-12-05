# Eval numbers

Synthetic FLAME heads, never a real face (one check on real photos gives only its mean, in "Fit calibration").
Each section says how its numbers were measured.

## Learned fit settings (#74)

Mean error in mm over all vertices of all heads, as `noseme_ml.eval.harness.evaluate` delivers them: `face`,
`nose`, `pronasale` and `tip projection` after a rigid alignment on the face region (no scale), `face, head
frame` with no alignment. 3 views: front, right45, left45.

`python scripts/learn_fit_weights.py compare`. The learned values are not in the repo: they come from FLAME
renders, so `python scripts/learn_fit_weights.py train` writes them to `assets/learned/fit_weights.json`
(gitignored, about 18 min on the GPU). They are **off by default**; `NOSEME_FIT_LEARNED=1` (or
`Fitter.load(learned=True)`) turns them on. They were trained on 240 rendered heads (seed 201) with the real
MediaPipe on the renders, the epoch picked on 60 more (seed 202). Test heads: the 60 identities of seed 0.
Fit time per head: about 0.05 s with and without them (0.043 to 0.050 s over two runs on a shared GPU).

| test heads | settings | face | nose | pronasale | tip projection | face, head frame |
|---|---|---|---|---|---|---|
| rendered, real MediaPipe (60) | hand-tuned | 3.26 | 2.69 | 3.63 | 4.39 | 5.68 |
| rendered, real MediaPipe (60) | learned | 2.29 | 2.20 | 2.83 | 2.03 | 4.23 |
| same identities, FLAME mean head | none | 2.97 | 2.93 | 3.78 | 2.33 | 4.82 |
| rendered with another skin, real MediaPipe (60) | hand-tuned | 3.26 | 3.12 | 3.07 | 3.94 | 6.08 |
| rendered with another skin, real MediaPipe (60) | learned | 3.41 | 2.93 | 3.70 | 2.32 | 5.52 |
| pixel noise only, `make_scenes` (60) | hand-tuned | 0.65 | 0.43 | 0.50 | 0.40 | 1.56 |
| pixel noise only, `make_scenes` (60) | learned | 1.15 | 0.98 | 1.05 | 0.93 | 2.68 |

Train (240) and validation (60) gains agree with the test: face 3.36 to 2.36 and 3.30 to 2.32, tip projection
4.18 to 1.87 and 4.22 to 1.64. "Another skin" is the FLAME texture space mean (non-commercial, `LICENSES.md`),
used only for this check. The learned trust keeps few landmarks (median 0.13, mean 1), so it gives up the
others: it wins where MediaPipe and the embedding disagree, and loses on ideal landmarks. Whether real photos
are more like the renders is the held-out check of #6, run locally with `NOSEME_FIT_LEARNED=1`.

## Fit calibration: landmark offsets and shape map

Same measures and views as the section above. `python scripts/build_landmark_bias.py --skins <baked
texture.png files>` measures both parts on 750 rendered heads (seed 201) and writes
`assets/learned/landmark_bias.npz` (gitignored). The fit uses the file when it is there:
`NOSEME_FIT_BIAS=offsets` keeps only the offsets, `NOSEME_FIT_BIAS=0` turns both off. No file: the fit of
before.

- **Offsets.** MediaPipe does not read its landmarks at the surface points of the dense embedding: on
  rendered heads the two differ by 3.4 mm RMS in the image. One fixed 3D offset per landmark leaves 2.3 mm.
  A free offset per view would leave 2.1 mm, so the bias hardly depends on the pose.
- **Shape map.** What is left differs from head to head and moves the fitted shape. A linear map (ridge
  regression, 100 coefficients) takes the fitted shape to the likeliest true one, then expression, focal
  and poses are refitted. It pulls the shape toward the average: about 0.4 on the first components.

The skin of the renders matters. Offsets measured on the plain skin of the renderer made the other skins
worse. Measured on baked photo-like skins (5 skins, each drawn on random FLAME heads) both parts carry over
to every skin below. Test heads: the 60 identities of seed 0. "Photo-like skin, held out": each of the 5
skins on those 60 heads, calibrated on the other 4 skins only. The texture-mean and the plain skin were
never used to calibrate. Fit time per head: 0.045 to 0.05 s with and without.

| test heads | settings | face | nose | pronasale | tip projection | face, head frame |
|---|---|---|---|---|---|---|
| any skin, FLAME mean head | none | 2.97 | 2.93 | 3.78 | 2.33 | 4.82 |
| photo-like skin, held out (300) | uncalibrated | 3.27 | 3.17 | 3.12 | 3.68 | 5.48 |
| photo-like skin, held out (300) | offsets | 2.93 | 2.90 | 4.15 | 3.06 | 5.30 |
| photo-like skin, held out (300) | offsets and shape map | 2.53 | 2.35 | 2.85 | 1.85 | 4.51 |
| texture-mean skin (60) | uncalibrated | 3.20 | 3.08 | 2.96 | 3.87 | 5.85 |
| texture-mean skin (60) | offsets | 2.75 | 2.52 | 3.76 | 2.84 | 5.47 |
| texture-mean skin (60) | offsets and shape map | 2.24 | 2.16 | 2.80 | 1.86 | 4.29 |
| plain skin (60) | uncalibrated | 3.26 | 2.69 | 3.63 | 4.39 | 5.68 |
| plain skin (60) | offsets | 2.70 | 2.50 | 3.52 | 2.72 | 6.39 |
| plain skin (60) | offsets and shape map | 2.36 | 2.32 | 2.80 | 2.03 | 4.41 |
| pixel noise only, `make_scenes` (60) | uncalibrated | 0.65 | 0.43 | 0.50 | 0.40 | 1.56 |
| pixel noise only, landmarks drawn with the offsets (60) | offsets | 0.65 | 0.43 | 0.48 | 0.37 | 1.54 |
| pixel noise only, landmarks drawn with the offsets (60) | offsets and shape map | 1.77 | 1.64 | 2.17 | 2.13 | 3.39 |

With both parts the fit beats the mean head and the uncalibrated fit on every skin and measure. The offsets
alone make the pronasale worse on the photo-like skins. The validation heads (seed 202) agree: face 3.29 to
2.70 on a held-out photo-like skin, 3.18 to 2.42 and 3.30 to 2.41 on the other two.

What to know about the shape map:

- It expects MediaPipe's errors. On ideal landmarks it costs 1.1 mm (the last row).
- It pulls every head toward the average. If MediaPipe follows real faces better than these renders, real
  noses come out too average. Photos have no true head to measure that.

Real photos (5 consenting volunteers, front and both 45 degree views, measured locally, nothing of them is
stored): a fifth of the landmarks is left out of the fit and predicted from it, 5 folds, calibrated without
that person's skin. Their mean reprojection error is 6.03 px uncalibrated, 3.36 px with the offsets and
5.06 px with both, better for every person in both cases. The same check on rendered heads gives 3.3, 1.7
and 2.4 px while the true error falls at each step, so a higher number with the map does not mean a worse
head.

## Accuracy on the 5000-head synthetic set (#223)

Synthetic heads, landmarks made by `render_scene`, not by MediaPipe: a floor for the real error.

Made and run with (the set and the CSV stay under `data/` and `outputs/`, gitignored):

```bash
export NOSEME_ASSETS=<assets folder>
env -u LD_LIBRARY_PATH uv run python -m noseme_ml.eval.dataset make --heads 5000 --seed 0 --out data/synth/v1
env -u LD_LIBRARY_PATH uv run python -m noseme_ml.eval.dataset run --set data/synth/v1 --csv outputs/synth/v1/errors.csv
# the mean-head table below: the same heads, the mean head instead of the fit, its own CSV
env -u LD_LIBRARY_PATH uv run python -m noseme_ml.eval.dataset run --set data/synth/v1 --fitter mean --csv outputs/synth/v1/mean.csv
```

Each run also writes its report as Markdown next to its CSV: `errors.md` and `mean.md`.

Set: seed 0, 5000 heads, 106 MB, made in 20 s (GPU). Conditions are in `docs/DATASET.md` section 8. Run: the real
`Fitter` on the RTX 5080, 5000 heads, **0 failed fits**, 0.063 s median per head (p90 0.086 s, max 0.19 s). That is
information, not a goal (DECISIONS row 22).

How the numbers are made: per head, the mean distance over the vertices of the face region or the nose region
(`face`, `nose`); the pronasale distance; the tip projection and alar base width errors (`docs/ML_INTERFACE.md`
section 6). These five are after a rigid alignment, no scale, fitted on the face region. `face_frame` and
`nose_frame` are in the contract head frame with no alignment, which is what the product delivers. `size_error_pct`
is the fitted head size against the true size. `face_size_known` and `nose_size_known` are the rigid errors if the
size were right. Percentiles are over heads (numpy linear rule).

### What we learn

1. **Size is the largest error.** The fitter reads the size from the iris. It recovers only part of it: the fitted
   size has a spread of 0.026 against 0.058 for the true size, and the fitted size moves 0.36 for every 1.0 the
   true size moves (corr 0.80). The median size error is 3.0 percent, p99 9.3 percent. With the right size the
   face error falls from 1.49 to 0.74 mm at p50 and from 5.55 to 2.84 mm at p99; the nose from 0.88 to 0.56 mm at p50
   and from 3.20 to 1.77 mm at p99. This is why 0.631 / 0.416 / 1.547 mm (50 heads of size 1.0) becomes
   1.754 / 1.040 / 3.532 mm (means over 5000 heads, size 0.9 to 1.1). Heads of size 0.95 to 1.0 give a face p50 of
   0.70 mm, close to the mean of the 50-head run. Any gain from a better size estimate (a reference of known size in the
   photo, a better iris reading) is the biggest the data shows.
2. **Landmark noise matters next**, as expected: the nose p50 goes 0.76, 0.83, 1.12 mm for 0.5, 1.5, 3 px, and p99
   1.96, 3.13, 3.53 mm.
3. **Little change** with a known focal (nose p50 0.89 given, 0.88 not), a 1 mm landmark bias (0.92 against 0.84),
   a wider shape spread (nose p50 0.87 at sigma 1, 0.98 at sigma 1.5 to 2), and how far the true nose is from the mean nose (nose p50
   0.84 to 0.93, quartile 1 to 4). No fit failed on an unusual nose.
4. **Profiles help only a little.** On the same 2496 heads, fitted with their first 3 views and with all 5: the
   medians are the same (nose 0.89 and 0.87 mm; tip projection 0.83 and 0.81 mm) and 5 views have the smaller error
   on 59 percent of heads (face), 60 (nose), 52 (tip projection), 52 (alar width). The tail moves little: face p99
   5.75 to 5.53 mm, nose p99 3.33 to 3.26 mm, tip projection max 6.73 to 6.21 mm. On this synthetic data the
   profile photos buy a small gain; the size and the noise matter more.
5. **The worst heads** are all large (size above 1.06), mostly with 3 px noise or a 1 mm bias, and the 20 worst
   have a nose error of 3.6 to 5.2 mm. None failed.

### All heads

| Measure (mm) | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| face | 1.754 | 1.489 | 3.400 | 5.549 | 8.078 |
| nose | 1.040 | 0.884 | 1.926 | 3.199 | 5.193 |
| pronasale | 1.349 | 1.137 | 2.670 | 4.528 | 6.684 |
| tip_projection | 0.983 | 0.824 | 2.000 | 3.640 | 6.212 |
| alar_base_width | 1.094 | 0.919 | 2.287 | 3.742 | 4.922 |
| face_frame | 3.532 | 2.987 | 6.788 | 10.958 | 16.449 |
| nose_frame | 3.753 | 3.155 | 7.312 | 11.919 | 18.614 |
| size_error_pct | 3.325 | 3.004 | 6.457 | 9.251 | 12.064 |
| face_size_known | 0.902 | 0.737 | 1.709 | 2.841 | 5.414 |
| nose_size_known | 0.625 | 0.555 | 1.099 | 1.765 | 2.754 |

The mean head (shape 0, no photos) on the same 5000 heads, for scale (`--fitter mean`):

| Measure (mm) | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| face | 4.519 | 4.144 | 7.016 | 10.419 | 16.044 |
| nose | 3.684 | 3.326 | 6.029 | 9.461 | 15.659 |
| pronasale | 4.717 | 4.148 | 8.331 | 13.378 | 24.241 |
| tip_projection | 3.118 | 2.529 | 6.510 | 11.220 | 20.091 |
| alar_base_width | 3.019 | 2.518 | 6.296 | 10.522 | 16.842 |
| face_frame | 7.815 | 7.019 | 12.737 | 19.427 | 29.395 |
| nose_frame | 8.288 | 7.293 | 14.443 | 22.228 | 35.812 |
| size_error_pct | 5.021 | 4.935 | 8.961 | 10.901 | 11.108 |
| face_size_known | 3.727 | 3.399 | 5.609 | 8.810 | 13.876 |
| nose_size_known | 3.431 | 3.088 | 5.514 | 9.045 | 14.396 |

### By condition, the failed fits and the worst heads

Cells are `p50 / p90 / p99 / max` in mm (the size column in percent). This is the text `run` prints.

#### Landmark noise (px)

| Landmark noise (px) | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 0.5 | 1667 | 0 | 1.30 / 2.41 / 3.31 / 4.07 | 0.76 / 1.38 / 1.96 / 2.53 | 0.69 / 1.47 / 2.43 / 3.52 | 0.77 / 1.61 / 2.38 / 3.41 | 2.50 / 5.28 / 6.87 / 8.30 |
| 1.5 | 1667 | 0 | 1.38 / 3.16 / 5.54 / 7.46 | 0.83 / 1.77 / 3.13 / 4.55 | 0.78 / 1.85 / 3.48 / 6.21 | 0.88 / 2.09 / 3.74 / 4.82 | 2.99 / 6.16 / 8.49 / 10.05 |
| 3 | 1666 | 0 | 1.94 / 4.35 / 5.96 / 8.08 | 1.12 / 2.44 / 3.53 / 5.19 | 1.06 / 2.57 / 4.00 / 5.20 | 1.23 / 2.86 / 4.14 / 4.92 | 3.94 / 7.69 / 10.28 / 12.06 |

#### Landmark bias (mm)

| Landmark bias (mm) | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 0 | 2501 | 0 | 1.45 / 3.23 / 5.34 / 7.29 | 0.84 / 1.84 / 3.11 / 4.47 | 0.79 / 1.89 / 3.39 / 5.04 | 0.88 / 2.12 / 3.50 / 4.79 | 2.95 / 6.37 / 9.19 / 11.26 |
| 1 | 2499 | 0 | 1.52 / 3.53 / 5.81 / 8.08 | 0.92 / 2.02 / 3.33 / 5.19 | 0.86 / 2.16 / 3.74 / 6.21 | 0.96 / 2.42 / 3.95 / 4.92 | 3.07 / 6.58 / 9.29 / 12.06 |

#### EXIF focal

| EXIF focal | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| not given | 2498 | 0 | 1.47 / 3.32 / 5.55 / 7.41 | 0.88 / 1.89 / 3.13 / 4.17 | 0.81 / 2.01 / 3.61 / 6.21 | 0.89 / 2.27 / 3.75 / 4.92 | 2.98 / 6.44 / 9.11 / 11.09 |
| given | 2502 | 0 | 1.51 / 3.43 / 5.53 / 8.08 | 0.89 / 1.96 / 3.26 / 5.19 | 0.83 / 2.00 / 3.67 / 4.80 | 0.94 / 2.30 / 3.74 / 4.84 | 3.03 / 6.50 / 9.37 / 12.06 |

#### Views

| Views | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 3 | 2504 | 0 | 1.52 / 3.41 / 5.55 / 8.08 | 0.90 / 1.94 / 3.13 / 5.19 | 0.84 / 2.04 / 3.67 / 5.04 | 0.93 / 2.28 / 3.71 / 4.92 | 3.01 / 6.43 / 9.30 / 12.06 |
| 5 | 2496 | 0 | 1.47 / 3.38 / 5.53 / 7.46 | 0.87 / 1.91 / 3.26 / 4.55 | 0.81 / 1.98 / 3.61 / 6.21 | 0.90 / 2.29 / 3.76 / 4.90 | 2.96 / 6.50 / 9.10 / 11.09 |

#### Head size

| Head size | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 0.9 to 0.95 | 1256 | 0 | 1.67 / 2.80 / 4.05 / 5.36 | 0.94 / 1.57 / 2.30 / 3.02 | 0.86 / 1.68 / 2.71 / 3.94 | 1.03 / 1.88 / 2.89 / 3.69 | 5.15 / 7.68 / 10.40 / 12.06 |
| 0.95 to 1 | 1272 | 0 | 0.70 / 1.49 / 2.53 / 3.13 | 0.52 / 0.93 / 1.47 / 2.06 | 0.38 / 1.02 / 1.76 / 3.01 | 0.41 / 1.13 / 1.82 / 2.73 | 1.90 / 3.95 / 5.80 / 7.84 |
| 1 to 1.05 | 1248 | 0 | 1.23 / 2.70 / 3.98 / 5.30 | 0.78 / 1.57 / 2.35 / 3.20 | 0.72 / 1.72 / 2.58 / 4.12 | 0.75 / 1.83 / 2.99 / 4.84 | 1.25 / 3.51 / 6.15 / 7.76 |
| 1.05 to 1.1 | 1224 | 0 | 2.81 / 4.86 / 6.79 / 8.08 | 1.57 / 2.74 / 3.79 / 5.19 | 1.53 / 2.90 / 4.29 / 6.21 | 1.78 / 3.16 / 4.46 / 4.92 | 4.10 / 7.28 / 9.04 / 10.41 |

#### Shape spread (sigma)

| Shape spread (sigma) | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 1 to 1.001 | 3302 | 0 | 1.48 / 3.29 / 5.23 / 7.24 | 0.87 / 1.85 / 3.00 / 4.06 | 0.81 / 1.94 / 3.37 / 5.20 | 0.91 / 2.19 / 3.32 / 4.82 | 2.91 / 6.36 / 9.24 / 11.29 |
| 1.001 to 1.5 | 858 | 0 | 1.43 / 3.27 / 5.34 / 7.46 | 0.84 / 1.95 / 3.00 / 4.55 | 0.78 / 2.00 / 3.68 / 4.80 | 0.88 / 2.26 / 4.08 / 4.90 | 3.05 / 6.31 / 9.30 / 11.26 |
| 1.5 to 2 | 840 | 0 | 1.62 / 4.02 / 6.71 / 8.08 | 0.98 / 2.31 / 3.81 / 5.19 | 0.89 / 2.38 / 4.26 / 6.21 | 0.98 / 2.61 / 4.37 / 4.92 | 3.28 / 6.86 / 9.10 / 12.06 |

#### Distance of the true nose from the mean nose (mm, quartiles)

| Distance of the true nose from the mean nose (mm, quartiles) | heads | failed | face | nose | tip_projection | alar_base_width | size_error_pct |
|---|---|---|---|---|---|---|---|
| 0.66 to 2.31 | 1250 | 0 | 1.40 / 3.32 / 5.27 / 7.24 | 0.84 / 1.86 / 2.92 / 3.91 | 0.79 / 1.94 / 3.63 / 4.30 | 0.92 / 2.19 / 3.40 / 4.70 | 2.89 / 6.28 / 9.06 / 10.95 |
| 2.31 to 3.11 | 1250 | 0 | 1.43 / 3.13 / 5.00 / 6.98 | 0.86 / 1.77 / 2.73 / 3.83 | 0.79 / 1.84 / 3.06 / 5.20 | 0.87 / 2.15 / 3.45 / 4.28 | 2.85 / 6.12 / 8.88 / 11.03 |
| 3.11 to 4.2 | 1250 | 0 | 1.55 / 3.49 / 5.46 / 7.20 | 0.90 / 1.99 / 3.19 / 4.06 | 0.84 / 2.03 / 3.50 / 6.21 | 0.93 / 2.37 / 3.72 / 4.79 | 3.01 / 6.50 / 9.38 / 12.06 |
| 4.2 to 15.18 | 1250 | 0 | 1.57 / 3.73 / 5.89 / 8.08 | 0.93 / 2.11 / 3.52 / 5.19 | 0.88 / 2.28 / 4.01 / 5.04 | 0.96 / 2.50 / 4.20 / 4.92 | 3.22 / 6.83 / 9.34 / 11.26 |

#### 3 views against 5 views, same heads

| 2496 heads with 5 views, 0 3-view refits failed | views | face | nose | tip_projection | alar_base_width | 5 views better |
|---|---|---|---|---|---|---|
| | first 3 of the 5 | 1.49 / 3.39 / 5.75 / 7.47 | 0.89 / 1.95 / 3.33 / 4.59 | 0.83 / 2.05 / 3.60 / 6.73 | 0.91 / 2.29 / 3.87 / 5.45 | |
| | all 5 | 1.47 / 3.38 / 5.53 / 7.46 | 0.87 / 1.91 / 3.26 / 4.55 | 0.81 / 1.98 / 3.61 / 6.21 | 0.90 / 2.29 / 3.76 / 4.90 | |
| share of heads where 5 views have the smaller error | | 59% | 60% | 52% | 52% | |

#### Failed fits

none

#### The 20 worst heads by nose

| head | nose | face | tip_projection | alar_base_width | noise_px | bias_mm | pass_focal | n_views | size | shape_sigma | nose_distance_mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 653 | 5.19 | 8.08 | 3.24 | 4.65 | 3 | 1 | 1 | 3 | 1.09679 | 1.83405 | 7.46194 |
| 904 | 4.55 | 7.46 | 4.40 | 4.78 | 1.5 | 1 | 1 | 5 | 1.07176 | 1.37802 | 6.17296 |
| 4573 | 4.47 | 7.29 | 4.61 | 3.74 | 1.5 | 0 | 1 | 5 | 1.09766 | 1.94388 | 5.53025 |
| 560 | 4.17 | 6.52 | 5.04 | 3.40 | 3 | 0 | 0 | 3 | 1.09972 | 1.64486 | 5.22321 |
| 521 | 4.06 | 7.20 | 4.28 | 4.36 | 3 | 1 | 1 | 5 | 1.09931 | 1 | 3.6528 |
| 1661 | 3.95 | 5.98 | 4.35 | 2.34 | 3 | 1 | 1 | 3 | 1.09328 | 1.92701 | 9.2518 |
| 2849 | 3.92 | 6.61 | 4.26 | 3.91 | 3 | 1 | 1 | 5 | 1.08202 | 1.51086 | 4.59616 |
| 1475 | 3.92 | 6.91 | 2.84 | 3.86 | 3 | 1 | 0 | 3 | 1.08925 | 1.70866 | 6.71888 |
| 1586 | 3.91 | 7.03 | 3.70 | 4.18 | 3 | 0 | 1 | 3 | 1.09566 | 1.28166 | 2.26732 |
| 931 | 3.84 | 6.84 | 3.40 | 4.79 | 1.5 | 0 | 0 | 5 | 1.09022 | 1.92769 | 3.97996 |
| 1084 | 3.83 | 6.79 | 4.25 | 3.71 | 1.5 | 1 | 1 | 3 | 1.09545 | 1.56608 | 2.50292 |
| 4097 | 3.81 | 6.99 | 3.02 | 4.72 | 3 | 1 | 1 | 5 | 1.08962 | 1.81166 | 3.5954 |
| 1172 | 3.81 | 5.60 | 4.14 | 3.17 | 3 | 0 | 0 | 5 | 1.07666 | 1.9127 | 7.23044 |
| 1558 | 3.75 | 7.19 | 3.36 | 4.70 | 1.5 | 1 | 0 | 5 | 1.09891 | 1 | 2.12836 |
| 2878 | 3.70 | 6.98 | 4.04 | 4.28 | 1.5 | 1 | 0 | 5 | 1.09582 | 1.72016 | 2.60058 |
| 2381 | 3.68 | 5.65 | 3.36 | 2.49 | 3 | 1 | 1 | 3 | 1.07706 | 1 | 5.5315 |
| 3509 | 3.68 | 5.88 | 2.24 | 3.75 | 3 | 1 | 1 | 3 | 1.09753 | 1 | 6.12015 |
| 4795 | 3.61 | 5.52 | 2.59 | 4.58 | 1.5 | 0 | 0 | 5 | 1.06909 | 1.93798 | 8.77624 |
| 3299 | 3.61 | 5.82 | 4.29 | 4.23 | 3 | 1 | 0 | 3 | 1.09536 | 1 | 2.32935 |
| 1373 | 3.60 | 6.33 | 3.67 | 4.53 | 3 | 1 | 1 | 3 | 1.06714 | 1 | 3.82637 |

Fit time per head (information, not a goal): p50 0.063 s, p90 0.086 s, max 0.190 s

### What this does not say

- The landmarks are the true points of a FLAME head plus Gaussian noise, a fixed per-landmark bias, and larger
  noise on points the camera cannot see. Real MediaPipe errors are not Gaussian and not independent between
  views. These numbers are a floor for the real error, not a forecast of it.
- The iris is a ring of four points of 11.7 mm diameter in every head. Real irises vary, so the size reading of the
  fitter is easier here than on real faces.
- Heads come from the first 100 shape components of FLAME 2023 and no expression; the fitter uses a FLAME head,
  so the model is always right. Real faces are outside FLAME by some amount.
- Percentiles are over heads. Within a head the error is a mean over the vertices of the region.
