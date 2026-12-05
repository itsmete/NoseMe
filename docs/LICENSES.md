# Models, data and licenses

Add a row the same day you add a model, checkpoint, dataset or large library. Flag non-commercial items.

| Name | Used for | Code license | Weights or data license | Commercial use | Fetched by |
|---|---|---|---|---|---|
| PyTorch `torch 2.10.0`, `torchvision 0.25.0` | Fitting, tensors, GPU kernels | BSD-3-Clause | none (library only) | Yes | `uv sync` (PyTorch wheel index, CUDA 13.0 or CPU) |
| MediaPipe `0.10.35` | Face landmarks, head pose (Tasks API) | Apache-2.0 | none (the model is the next row) | Yes | `uv sync` |
| `face_landmarker.task` (MediaPipe Face Landmarker, float16) | 478 landmarks, 52 blendshapes, head transform | Apache-2.0 | Apache-2.0 | Yes | `scripts/fetch_assets.sh` |
| MediaPipe Tasks Vision for the web (`@mediapipe/tasks-vision` 0.10) | Face check in the browser before upload (#99): head angle, sharpness, slot hint. Runs locally, nothing is sent | Apache-2.0 | `face_landmarker.task`, Apache-2.0 (row above) | Yes | `npm ci`, `npm run vision` in `web/` |
| Schibsted Grotesk font (`@fontsource/schibsted-grotesk` 5.3.0, weights 400, 500, 600) | The web app's type (#139, MC's design). Bundled by Vite into `web/dist`, so it loads offline on the demo LAN; no Google Fonts or CDN | OFL-1.1 (SIL Open Font License 1.1), notice in the package LICENSE file | none | Yes. Keep the OFL notice; do not sell the font by itself | `npm ci` in `web/` |
| OpenCV `opencv-contrib-python` (comes with MediaPipe) | PnP, image ops, multi-band texture blend | Apache-2.0 (wheel packaging MIT) | none | Yes | `uv sync`. Install no other OpenCV package. |
| trimesh | Mesh loading, OBJ and GLB export | MIT | none | Yes | `uv sync` |
| pygltflib | Writing the GLB | MIT | none | Yes | `uv sync` |
| pillow-heif | HEIC photos (iPhone) | BSD-3-Clause. The wheels bundle libheif and libde265 (LGPL-3.0, dynamically linked) and x265 (GPL-2.0). **Flag: GPL part.** | none | Unclear. Keep the LGPL notices. Do not ship the wheel inside a closed product because of x265. HEVC may carry patent terms. | `uv sync` |
| numpy, scipy, pydantic, pillow | Arrays, solvers, schemas, images | BSD-3-Clause, BSD-3-Clause, MIT, MIT-CMU | none | Yes | `uv sync` |
| uv, ruff, pytest, jsonschema | Dev tools only, not shipped | MIT or Apache-2.0 | none | Yes | `uv sync` (group `dev`) |
| FLAME 2023 Open `flame2023_Open.pkl` | The head model (5023 vertices, 300 shape and 100 expression components) | n/a | CC-BY-4.0. Credit the FLAME authors (README, app). No defamatory or fake use of a real person. | Yes, with credit | By hand: log in at https://flame.is.tue.mpg.de/ (MC). See README Setup. |
| `FLAME_masks.pkl` (nose, face, lips, eye region masks) | Choose the nose vertices to edit | SMIRK repo MIT (`georgeretsi/smirk`) | MPI, derived from FLAME. **Flag: terms unclear, treat as non-commercial.** | Unclear | `scripts/fetch_assets.sh` (SMIRK, pinned commit) |
| `head_template.obj` (FLAME template with UVs) | UV layout and texture bake | SMIRK repo MIT | MPI, derived from FLAME. **Flag: terms unclear, treat as non-commercial.** | Unclear | `scripts/fetch_assets.sh` (SMIRK, pinned commit) |
| `mediapipe_landmark_embedding.npz` (105 MediaPipe points on FLAME) | Landmark fitting in v1 | SMIRK repo MIT | MPI. **Flag: non-commercial.** The dense replacement in `docs/RESEARCH.md` section 4 drops it. | No | `scripts/fetch_assets.sh` (SMIRK, pinned commit) |
| MediaPipe `canonical_face_model.obj` (468-point face mesh, pinned commit of `google-ai-edge/mediapipe`) | Reference mesh for the dense MediaPipe to FLAME embedding | Apache-2.0 | Apache-2.0 | Yes | `scripts/fetch_assets.sh` |
| `mediapipe_dense_embedding.npz` (generated, all 468 MediaPipe points as FLAME triangle plus barycentrics) | Landmark fitting: more nose points than the 105-point file | Own code | Built from the canonical mesh, the FLAME topology and the 105-point MPI file as registration input. **Flag: lineage from the non-commercial seed, treat as non-commercial until rebuilt without it.** | Unclear | `uv run python scripts/build_mediapipe_embedding.py` |
| `selfie_multiclass_256x256.tflite` (MediaPipe Image Segmenter, multiclass selfie) | Texture: keeps background and clothes off the head, finds the hair for the scalp fill and the hair volume (#9). Runs locally | Apache-2.0 | Apache-2.0 | Yes | `scripts/fetch_assets.sh` |
| Face parsing BiSeNet `resnet34_v2.pt` (`yakhyo/face-parsing`) | Skin, hair, glasses, brow and lip masks for the texture | MIT | Trained on CelebAMask-HQ. **Flag: non-commercial.** | No | `scripts/fetch_assets.sh` |
| NoseMe volunteer dev set | Tuning and eval of the pipeline on real heads | n/a | Own photos with consent. Event use only, deleted 6 Dec, never in Git (RULES.md section 5). | No | By hand, into `data/` (gitignored) |
| FLAME texture space `FLAME_texture.npz` (albedo PCA from FFHQ, via the TF_FLAME repo) | Design draft only (`web/design/drafts`), read from a converted copy in `outputs/design/`. Also allowed for local eval runs (a second skin for rendered test heads, #74; MC, 5 Dec ~23:35): only result numbers may be written down, nothing made from it is saved or committed. Not in the product unless MC decides so. | n/a | CC BY-NC-SA 4.0. Cite FFHQ and TF_FLAME. **Flag: non-commercial, share-alike.** | No | By hand (MC) into `assets/flame/` (gitignored) |
