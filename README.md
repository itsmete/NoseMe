# NoseMe

A textured, person-specific 3D head from three phone photos, with nose editing tools in mm and
degrees, and a before and after comparison. Built for the Marmara AI Hackathon, 5 and 6 December 2026.

Status: in development. The setup steps below grow as the issues land.

## Start here

1. Read `RULES.md`. It binds every human and agent in this repo.
2. Run `scripts/setup-hooks.sh` once. It turns on the soft protection for `master`.
3. Set up the ML environment: see Setup below. Running the app: TBD (issue 16).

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
   ```

   VGGT needs a CUDA GPU (about 3 GB more on it). The doctor lists these files and prints the face shape in
   use. Whatever is absent or fails to load, the pipeline says so once and falls back the same way.
   `report.json` names the source in `versions.shape`.

## Hardware

TBD. Development runs on an NVIDIA RTX 5080 Laptop GPU (16 GB).

## Models and licenses

See `docs/LICENSES.md`. Non-commercial items are flagged there.

## Credits

Built by Mete Cakir and TM. Coding assistants: Claude Code (Anthropic). Final wording: TBD by the team.
