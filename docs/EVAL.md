# Eval numbers

Synthetic FLAME heads only, never a real face. Mean error in mm over all vertices of all heads, as
`noseme_ml.eval.harness.evaluate` delivers them: `face`, `nose`, `pronasale` and `tip projection` after a rigid
alignment on the face region (no scale), `face, head frame` with no alignment. 3 views: front, right45, left45.

## Learned fit settings (#74)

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
