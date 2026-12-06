# NoseMe

Türkçe: [README_TR.md](README_TR.md)

A textured, person-specific 3D head from three phone photos, with nose editing tools in mm and
degrees, and a before and after comparison. Built for the Marmara AI Hackathon, 5 and 6 December 2026.

Status: in development. The setup steps below grow as the issues land.

## Start here

1. Read `RULES.md`. It binds every human and agent in this repo.
2. Run `scripts/setup-hooks.sh` once. It turns on the soft protection for `master`.
3. Set up the ML environment (Setup below), then start the app (Running the app below).

## Setup

Python 3.12, uv, and an NVIDIA GPU with a current driver (CUDA 13.0 wheels, RTX 5080 is sm_120).

1. Install uv without sudo (system pip is externally managed):

   ```bash
   python3 -m venv ~/.local/share/uv-bootstrap
   ~/.local/share/uv-bootstrap/bin/pip install uv==0.13.11
   ln -sf ~/.local/share/uv-bootstrap/bin/uv ~/.local/bin/uv
   ```

2. Install the ML environment. `uv sync --extra cu130` needs about 7 GB for the venv, hardlinked from the
   shared uv cache, so worktrees do not copy torch. CPU only (CI): `uv sync --extra cpu`. The two extras
   exclude each other.

   ```bash
   uv sync --extra cu130
   ```

3. Download the model files that need no login (about 100 MB, sha256 checked):

   ```bash
   scripts/fetch_assets.sh
   ```

4. Place FLAME by hand. Log in at <https://flame.is.tue.mpg.de/>, download FLAME 2023 (the Open version) and
   copy `flame2023_Open.pkl` to `assets/flame/flame2023_Open.pkl`. `assets/` is gitignored. To share one
   folder between several worktrees, set `NOSEME_ASSETS=/path/to/assets` for the script and the doctor.
5. Build the dense landmark embedding from FLAME (a few seconds; it writes
   `assets/flame/mediapipe_dense_embedding.npz`, which the real pipeline needs to start):

   ```bash
   uv run python scripts/build_mediapipe_embedding.py
   ```

   Without it `warmup()` fails and `/healthz` never turns ready (#268).
6. Check everything:

   ```bash
   uv run python -m noseme_ml.doctor --require-gpu
   ```

   It prints the torch, CUDA and GPU facts, runs a matmul and a `scatter_add` on the GPU, checks MediaPipe
   and OpenCV, and lists each asset as OK or MISSING with where to get it. Missing assets do not fail it.
7. Tests: `uv run pytest -q -m "not gpu and not assets"` (what CI runs). Locally also run
   `uv run pytest -q -m "gpu or assets"`.
8. The face shape from SMIRK, refined by VGGT's 3D points of the face (non-commercial, see
   `docs/LICENSES.md`). It is used by default when their files are in `assets/`; without VGGT's files the
   shape is SMIRK's alone, without SMIRK's the landmark fit's. `NOSEME_SHAPE=fit`, `smirk` or `vggt`
   overrides that. Place by hand `assets/smirk/weights/SMIRK_em1.pt` (the Google Drive link in the SMIRK
   README), `assets/flame/FLAME2020/generic_model.pkl` (FLAME 2020 from the FLAME site) and
   `assets/vggt/weights/model.safetensors` (`facebook/VGGT-1B` on Hugging Face, about 5 GB), clone VGGT's code
   and put `timm` next to them, outside the environment and `uv.lock`:

   ```bash
   git clone https://github.com/facebookresearch/vggt assets/vggt/repo
   uv pip install --no-deps --target assets/smirk/pylib timm==0.9.16 huggingface_hub safetensors pyyaml
   uv pip install --no-deps --target assets/vggt/pylib einops
   ```

   VGGT needs a CUDA GPU (about 3 GB more on it). The doctor lists these files and prints the face shape in
   use. Whatever is absent or fails to load, the pipeline says so once and falls back the same way.
   `report.json` names the source in `versions.shape`.

## How it works

1. **Photos.** The web app takes three required photos (front and both 45°) and optional profiles, extra photos
   and a short video. Each photo is checked in the browser (MediaPipe: one face, angle, sharpness) and again on
   the server (`docs/API.md`).
2. **Head shape.** The head is a FLAME mesh. SMIRK predicts its shape from the photos, and VGGT's 3D points of
   the face refine it (`docs/DECISIONS.md` rows 32, 33 and 36); the size comes from the iris (row 34). With the
   90° profiles, a nose step fits the nose to the photo's profile line, from the root between the eyes to the
   tip (row 35). Without SMIRK's or VGGT's files the pipeline falls back to the landmark fit.
3. **Texture.** The photos are projected onto the head's UV map and blended. Face parsing keeps hair, glasses and
   background out of the skin. Parts the photos do not show are filled from similar skin of the same person
   (decision 26).
4. **Nose tools.** 12 tools in mm and degrees move a weighted nose region (`docs/ML_INTERFACE.md`,
   `docs/AESTHETICS.md`). The editor shows the change live, and the compare screen shows before and after, a
   signed diff map and the measures.
5. **Export.** A GLB or OBJ head with `changes.json`, and an A4 "Pafta" sheet as PNG or PDF.

Everything runs on one machine. No face photo leaves it (decision 6).

## Running the app

After Setup:

```bash
cd web && npm ci && npm run vision && npm run build && cd ..
uv run python -m noseme_api
```

Open `http://<laptop address>:8000`; a phone on the same Wi-Fi works too. The API serves the built web app at
`/`. For web development, run `npm run dev` in `web/` against a running API, or `npm run dev:mock` with no API
at all (`web/README.md`, `api/README.md`). Uploads live in `data/` and are deleted 12 hours after their last
change. At the end of the event run `uv run python -m noseme_api.purge`.

## Hardware

Developed and tested on one laptop: NVIDIA RTX 5080 Laptop GPU (16 GB), Linux, CUDA 13.0 wheels. The API process
with SMIRK and VGGT loaded holds about 6 to 7 GB of GPU memory (about 4.5 GB without VGGT). The code stays
device-portable (decision 11). CPU-only runs work for the tests but are too slow for the demo.

## Models and licenses

See `docs/LICENSES.md` for every model, weight and dataset with its licence.

**This project is non-commercial.** These parts allow research or non-commercial use only:

- FLAME 2020, which SMIRK predicts for (MPI). The FLAME-derived masks, template and landmark embedding are
  treated the same way.
- SMIRK's weights, trained with FLAME 2020.
- VGGT-1B's weights (CC BY-NC 4.0). The gated `VGGT-1B-Commercial` checkpoint would lift this one.
- The BiSeNet face-parsing weights, trained on CelebAMask-HQ.
- The NoW validation set (MPI), used only to measure shape error. It is never in Git or the product.

FLAME 2023 Open, the base head model, is CC-BY-4.0.

## Limitations

- **Size is the largest error.** One photo set has no ruler, so the head's size comes from the iris and is only
  partly right (`docs/EVAL.md`). A fixed correction calibrated on real scans did not help and is not used
  (decision 34).
- **Measured shape error.** On 18 real people with 3D scans (NoW validation), the median scan-to-mesh error,
  scale-aligned, is 1.24 mm for the landmark fit, 1.00 mm for SMIRK and 0.82 mm for SMIRK with VGGT, the
  shape in use (1.52, 1.22 and 1.10 mm at the head's own size).
  Synthetic heads misled us once: a setting that won there did not win on real scans.
- **Texture.** Parts no photo shows (under the chin, behind the ears, the scalp under hair) are filled, not seen.
  Hair is an approximation on the head, not strands.
- **Nose edits are geometric.** The tools move the surface by set amounts; they do not predict a surgical
  outcome or tissue behaviour. The aesthetic bands are guides, not targets (decision 30).

## Credits

Built by Mete Cakir and TM. Coding assistants: Claude Code (Anthropic). Final wording: TBD by the team.
