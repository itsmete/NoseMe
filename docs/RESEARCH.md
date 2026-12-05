# ML stack research (5 Dec 2026)

Status: input for issues 3 to 13. From a read-only research run. Nothing benchmarked: times are estimates.
"Unverified" means exactly that. Licenses go to `docs/LICENSES.md` when a thing is added.

## 1. Environment

| Item | Choice | Why |
|---|---|---|
| torch | `torch==2.10.0`, `torchvision==0.25.0` from `https://download.pytorch.org/whl/cu130` | cu130 wheels hold sm_120 (RTX 5080) and sm_90 (H200). cu126 and older have no sm_120. nvcc 13.0 is on this machine. |
| CI | CPU torch wheel (uv extra `cpu`, conflicting with extra `cu130`) | No 3 GB CUDA download in CI |
| Landmarks | `mediapipe==0.10.35` | 1.3.0 (3 Dec) is a C-API rewrite. Avoid. It pulls `opencv-contrib-python`: install no other OpenCV. |
| Others | `numpy scipy trimesh pygltflib pillow pillow-heif pydantic` | HEIC: iPhone photos |
| Not in v1 | nvdiffrast (non-commercial, open sm_120 gradient bug #245), pytorch3d (stale install docs; a third-party cu130 wheel exists, sm_120 unverified) | v1 needs no differentiable renderer |
| Disk | venv about 7 GB, v1 weights about 0.1 GB | 31 GB free. `UV_LINK_MODE=hardlink`. |

## 2. Assets

| Asset | Source | License | Notes |
|---|---|---|---|
| `flame2023_Open.pkl` | flame.is.tue.mpg.de, login needed (MC) | CC-BY-4.0, credit, no defamatory or fake use | 5023 vertices, 9976 faces, 300 shape, 100 expression. Loads with a restricted numpy unpickler (no chumpy). |
| `FLAME_masks.pkl` | FLAME site, or SMIRK repo `assets/FLAME_masks/` | MPI (unclear, flag) | Keys: `nose` (379 v), `face`, `forehead`, `lips`, `eye_region`, `scalp`, `neck`, `boundary`, ears, eyeballs |
| `head_template.obj` (UVs) | SMIRK repo `assets/head_template.obj` | MPI (unclear, flag) | 5023 v, 5118 vt: GLB has 5118 vertices after the seam split |
| `mediapipe_landmark_embedding.npz` | SMIRK or metrical-tracker | MPI non-commercial (flag) | Only 105 of 478 points. Replace in v2 with our own dense embedding (below). |
| `face_landmarker.task` | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` | Apache-2.0 | 478 points with iris, 52 blendshapes, head transform |
| Face parsing BiSeNet | `https://github.com/yakhyo/face-parsing` releases `resnet34_v2.pt` (95 MB) or `resnet18_v2.pt` (55 MB) | MIT code, weights trained on CelebAMask-HQ: non-commercial (flag) | skin, hair, glasses, brows, lips masks |
| Fallback template | ICT-FaceKit (MIT) | MIT | Only if FLAME download fails |

## 3. Pipeline v1 (aim: end to end in about 6 hours, 6 to 10 s total)

| Stage | Method | Est. time |
|---|---|---|
| Ingest | EXIF transpose, EXIF 35 mm focal as focal init, HEIC | 0.3 s |
| Landmarks | MediaPipe 478 + head transform, per photo | 0.2 s |
| Masks | BiSeNet parsing | 0.1 s |
| Scale | Iris diameter 11.7 ± 0.5 mm (about 4 percent error) so slider mm are real mm | 0 |
| Fit | Own torch fitter, no renderer: shared shape (first 100 PCs to start), shared focal, per-view rigid pose and expression; robust landmark reprojection with visibility weights from normals; init by `cv2.solvePnP` | 2 to 4 s |
| Nose | Per-vertex offsets on the dilated `nose` mask (about 500 v), uniform Laplacian, fade at the border; data: multi-view reprojection of about 40 nose landmarks (`NOSE_LANDMARK_IDS` in metrical-tracker `flame/mediapipe/landmarks.py` as a start) | 1 to 2 s |
| Texture | Own UV bake at 2048: texel to triangle map once, point z-buffer visibility, weight = cos^p x parsing mask x sharpness, per-view gain in linear RGB, multi-band blend (`cv2.detail.MultiBandBlender`, check it exists), push-pull fill, scalp from hair color | 1 to 2 s |
| Export | trimesh or pygltflib GLB, contract outputs | 0.3 s |

Load every model at start (`warmup()`). Cold start is 10 to 30 s. No `torch.compile`.

## 4. Upgrades v2, by likeness gain per hour

1. Blending, exposure matching, sharpness weights (1 to 1.5 h).
2. Video frames as extra views (1.5 h, +5 points).
3. Dense MediaPipe to FLAME embedding for all 468 points: register MediaPipe `canonical_face_model.obj` (Apache-2.0) to FLAME, closest-point barycentrics (1 h). More nose points, and drops the non-commercial file. Do it early in issue 7.
4. Profile silhouette loss from ±90 photos: mesh outline against the mask edge by distance transform, no renderer (2 h). DAViD foreground model (MIT, ViT-B ONNX 449 MB).
5. Normal consistency on the nose from DAViD normals (MIT, 449 MB) (3 to 4 h).
6. Subdivide the nose region once, carry weights and UVs (1 h).
7. MoGe-2 metric point maps (MIT, 419 MB) on nose vertices (3 h, lower confidence).

## 5. Do not use

VHAP, Pixel3DMM, SHeaP, MICA, DECA, EMOCA, VGGT weights (non-commercial and or old stacks, calibrated rigs, minutes per fit). Skullptor (research-only, no trained model). Depth Anything V2 Base and larger, Sapiens (non-commercial). Generic image-to-3D models (they invent detail; the organizers warn). Read their code for ideas only.

## 6. Top risks

| Risk | Fallback |
|---|---|
| FLAME download blocked | ICT-FaceKit (MIT) |
| Nose still average | Nose offsets, then profile silhouette, then normals. Overlay mesh on the profile photo. |
| sm_120 breaks an extension | v1 is pure torch ops |
| Texture ghosting or seams | Winner-take-most weights with feathering, parsing masks. Worst case: front view only. |
| Wrong scale or over 60 s | Iris scale with FLAME mean as a bound. Cap iterations, 1024 texture. |
