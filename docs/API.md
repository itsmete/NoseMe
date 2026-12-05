# HTTP API v1.0

Status: frozen when the PR for issue 15 merges. A change needs a PR, MC's OK and a comment on issues 16 to 19.
The JSON schemas `shared/contracts/api_*.schema.json` are part of this contract. The API wraps
`docs/ML_INTERFACE.md`; file formats, units, view ids, stage ids and QC codes come from there.

## 1. Basics

| Rule | Value |
|---|---|
| Base path | `/api/v1`. `/healthz` sits at the root. |
| Web app | The API also serves the built web app at `/`, so the demo has one address and no CORS. In development, allowed origins come from `NOSEME_CORS_ORIGINS`. |
| Format | JSON, UTF-8, `snake_case`. Uploads are `multipart/form-data` with one field, `file`. |
| Ids | Random, 22 URL-safe characters (128 bits), for captures, jobs and extra photos. No endpoint lists captures or jobs. |
| Access | No login, local network only. Knowing an id is the access. |
| Times | ISO 8601 with offset. Durations in ms. |
| Text | Every `message` is plain Turkish, safe to show as is. |
| Docs | OpenAPI at `/openapi.json`, browsable at `/docs`. |
| Progress | Polling. Ask `GET /api/v1/jobs/{id}` every `poll_ms` (from `/api/v1/limits`, 500 ms by default). Count seconds on the client between polls. |
| Limits | Never hard-code them in the web app. Read `GET /api/v1/limits` once at start (section 3.1). |

## 2. Flow

```
GET    /api/v1/limits                          -> size, type and time limits (once, at start)
POST   /api/v1/captures                        -> capture (empty)
PUT    /api/v1/captures/{id}/inputs/front      -> capture with QC   (each slot, any order; PUT again replaces)
POST   /api/v1/captures/{id}/extras            -> capture with QC   (optional, any angle, one photo per request, any number)
POST   /api/v1/captures/{id}/jobs              -> job (queued)
GET    /api/v1/jobs/{job_id}                   -> every 500 ms until status is done or failed
GET    /api/v1/jobs/{job_id}/files/head.glb    -> and tools.json, landmarks.json, views.json
POST   /api/v1/jobs/{job_id}/export            -> zip: model + changes.json
DELETE /api/v1/captures/{id}                   -> all inputs, jobs and results are gone
```

## 3. Endpoints

| Method and path | Body | Success | Errors |
|---|---|---|---|
| `GET /healthz` | - | 200 health | - |
| `GET /api/v1/limits` | - | 200 limits | - |
| `POST /api/v1/captures` | - | 201 capture | `queue_full`* |
| `GET /api/v1/captures/{id}` | - | 200 capture | `not_found` |
| `PUT /api/v1/captures/{id}/inputs/{slot}` | `file` | 200 capture | `not_found`, `job_active`, `file_too_large`, `unsupported_file` |
| `DELETE /api/v1/captures/{id}/inputs/{slot}` | - | 200 capture | `not_found`, `job_active` |
| `POST /api/v1/captures/{id}/extras` | `file` | 201 capture | `not_found`, `job_active`, `file_too_large`, `unsupported_file` |
| `DELETE /api/v1/captures/{id}/extras/{extra_id}` | - | 200 capture | `not_found`, `job_active` |
| `POST /api/v1/captures/{id}/jobs` | - | 202 job | `not_found`, `not_ready`, `job_active`, `queue_full` |
| `GET /api/v1/jobs/{id}` | - | 200 job | `not_found` |
| `GET /api/v1/jobs/{id}/files/{name}` | - | 200 file | `not_found`, `job_not_done` |
| `POST /api/v1/jobs/{id}/export` | export request | 200 zip | `not_found`, `job_not_done`, `invalid_changes` |
| `DELETE /api/v1/captures/{id}` | - | 204 | `not_found` |
| `GET /api/v1/demo/{name}` | - | 200 file | `not_found` |

\* Only when the store is full (`NOSEME_CAPTURES_MAX`). `{slot}` is one of `front`, `right45`, `left45`,
`right90`, `left90`, `video` (as in `docs/ML_INTERFACE.md` section 2). Any other slot is `invalid_request`.
`{extra_id}` is the `id` of one of the capture's `extras`. Any other is `not_found`.
Every endpoint can also answer `invalid_request` and `internal`.

### 3.1 Health and limits

`/api/v1/limits` tells the web app the limits of this server. They come from the settings (section 5), so
development and production may differ. Schema: `api_limits.schema.json`. 1 MB is 1,048,576 bytes.

```json
{
  "photo": {"max_bytes": 20971520, "types": ["image/jpeg", "image/png", "image/heic"]},
  "video": {"max_bytes": 104857600, "max_seconds": 15, "types": ["video/mp4", "video/quicktime"]},
  "job_timeout_s": 600,
  "poll_ms": 500
}
```

The web app sets its controls from these numbers. Before the upload it offers to compress a photo over
`photo.max_bytes`, and to clip a video longer than `video.max_seconds` or bigger than `video.max_bytes`.
The API still checks size and type. QC checks the video length.

`/healthz` answers 200 as soon as the process runs, also while `warmup()` loads the models. Schema:
`api_health.schema.json`.

```json
{"status": "ok", "api_version": "1.0", "pipeline": "real", "ready": true, "queue": {"running": 1, "waiting": 0}}
```

| Field | Meaning |
|---|---|
| `pipeline` | `real` (GPU) or `fake` (copies the fixtures, for web development and tests) |
| `ready` | `false` while `warmup()` runs. Jobs started now wait in the queue until it ends. |

### 3.2 Capture

One person's inputs and the latest QC report. Schema: `api_capture.schema.json`.

```json
{
  "id": "q3Zt9hVb2kLmN0pQrS1uVw",
  "created_at": "2026-12-06T12:31:04+03:00",
  "inputs": {
    "front": {"type": "image/jpeg", "bytes": 2483021, "uploaded_at": "2026-12-06T12:31:09+03:00"},
    "right45": null,
    "left45": {"type": "image/heic", "bytes": 1840112, "uploaded_at": "2026-12-06T12:31:15+03:00"},
    "right90": null,
    "left90": null,
    "video": null
  },
  "extras": [
    {"id": "Xb7kP2mQ9sLt4VwZ0aRc1d", "type": "image/jpeg", "bytes": 2210554, "uploaded_at": "2026-12-06T12:31:17+03:00"},
    {"id": "m4Rt8YcN1qWe6UiO3pAs5D", "type": "image/png", "bytes": 3305871, "uploaded_at": "2026-12-06T12:31:18+03:00"}
  ],
  "qc": {"version": "1.0", "ok": false, "photos": ["..."], "warnings": ["..."]},
  "ready": false,
  "job_id": null
}
```

| Field | Meaning |
|---|---|
| `inputs` | All six slots, always present. `null` when empty. The API never sends an input back. |
| `extras` | The extra photos, in the order they were added. Always present, `[]` when none. Each has an `id`, used to remove it. Rules below. |
| `qc` | The QC report for the whole set (`qc.schema.json`), made right after each upload or removal. `null` before the first upload. An empty required slot gives a `missing_photo` error: show it as an empty slot, not as a red warning. |
| `ready` | `true` when `front`, `right45` and `left45` are there and `qc.ok` is `true`. Only then can a job start. Extras never change it. |
| `job_id` | The latest job of this capture, or `null`. Lets the web app resume after a reload. |

Upload rules:

| Rule | Value |
|---|---|
| Photo slots | `limits.photo`: JPEG, PNG or HEIC, 20 MB by default. The API checks the file's first bytes, not its name. |
| `video` slot | `limits.video`: MP4 or MOV, 100 MB by default. Length and content are QC's job: an unusable video gives the `info` warning `video_unusable` and the model uses the photos only. |
| Replace | `PUT` to a filled slot replaces the file. The original file name is never stored. |
| While a job of this capture is `queued` or `running` | Uploads and removals answer 409 `job_active`. |
| QC time | Under 1 s for photos. A video can take longer. QC checks the whole set after each change, so many extras make each answer slower. |

Extra photos (DECISIONS row 25): any number, from any angle, on top of the six slots.

| Rule | Value |
|---|---|
| Add | `POST .../extras` with one `file`. One photo per request: send one request for each photo. The answer is 201 with the capture and the header `Location: /api/v1/captures/{id}/extras/{extra_id}`, which names the new extra even when uploads overlap. The new extra goes to the end of `extras`. |
| File | As for a photo slot: `limits.photo`, the type comes from the first bytes, the file name is never stored. A video is `unsupported_file` with the photo text. |
| Count | No limit on uploads. The ML uses at most 12 extras and video frames together in one job (DECISIONS row 29); the rest show in `report.json` `inputs.items` as not used, with `reason` `duplicate`. A cap on uploads would need MC's OK and come as a new `limits` field. |
| Remove | `DELETE .../extras/{extra_id}` deletes the file and answers 200 with the capture. The extras after it move up one place. To replace an extra, remove it and add the new one. |
| Id and place | An extra's `id` never changes and is never used again. QC's `extra_index` is the extra's 0-based place in `extras` of the same answer, so a removal can change it. Keep the `id` between answers, never the index. |
| QC | Each extra has one entry in `qc.photos` with `view` `"extra"`, its `extra_index`, `face_found` and, when measured, `yaw_deg`, `pitch_deg`, `roll_deg`: QC's quick estimate, with the signs of `docs/ML_INTERFACE.md` section 2, row "Angle in `qc.json`": yaw and roll as in `report.json`, but pitch is positive when the nose points up, which is a camera below the face (the opposite of `report.json`). |
| Warnings only | An extra gives only `warning`s, with its `extra_index`: `extra_no_face` (no face or no angle) and `extra_duplicate` (almost the same as another photo). They never make `qc.ok` false and never block a job. |
| Job | The job gives every extra to the ML in the order of `extras` (`CaptureSet.extras`), also one with a warning. The ML places each by its measured angle and leaves out what it cannot use. `report.json` `inputs.items` gives each input's angle, `used` and, when not used, a `reason`. Its `extra_index` is the place in `extras` when the job started. |

### 3.3 Job

One reconstruction. Schema: `api_job.schema.json`.

```json
{
  "id": "Hk2s0Pq9VnB7xYtR4wL1aZ",
  "capture_id": "q3Zt9hVb2kLmN0pQrS1uVw",
  "status": "running",
  "queue_position": 0,
  "stage": "fit",
  "stage_progress": 0.4,
  "progress": 0.24,
  "message": "Kafa modeli oturtuluyor",
  "created_at": "2026-12-06T12:31:20+03:00",
  "started_at": "2026-12-06T12:31:20+03:00",
  "finished_at": null,
  "elapsed_ms": 3150,
  "error": null,
  "files": null
}
```

| Field | Meaning |
|---|---|
| `status` | `queued`, then `running`, then `done` or `failed`. A deleted job answers 404. |
| `queue_position` | 1 is next in line. 0 when not `queued`. |
| `stage`, `stage_progress` | ML stage id and its fraction 0 to 1. `null` while `queued`. |
| `progress` | The whole job, 0 to 1. It never goes down. Stage weights below. |
| `message` | One Turkish line for the progress screen (table below). |
| `elapsed_ms` | From `created_at` to now, or to `finished_at`. For F18. |
| `error` | `null`, or `{"code", "stage", "message"}` when `failed`. Codes in section 4.2. |
| `files` | `null` until `done`. Then a map from each name in section 3.4 to its URL path. |

| `stage` | Weight | `message` |
|---|---|---|
| (`queued`) | - | `Sırada bekliyor. Sıranız: {n}.` (`Sistem hazırlanıyor.` while `ready` is `false`) |
| `qc` | 0.05 | `Fotoğraflar kontrol ediliyor` |
| `landmarks` | 0.05 | `Yüz noktaları bulunuyor` |
| `fit` | 0.35 | `Kafa modeli oturtuluyor` |
| `nose` | 0.20 | `Burun kişiye uyarlanıyor` |
| `texture` | 0.20 | `Ten dokusu giydiriliyor` |
| `tools` | 0.10 | `Burun araçları hazırlanıyor` |
| `export` | 0.05 | `Model kaydediliyor` |
| (`done`) | - | `Model hazır.` |

The weights may be tuned without a version change. One job runs at a time on the GPU; the others wait in
order. A job that runs longer than `NOSEME_JOB_TIMEOUT_S` (600 s, the event's 10-minute rule) fails with
`timeout`.

### 3.4 Files

`GET /api/v1/jobs/{id}/files/{name}`, only when the job is `done`. The files are the ML output folder
(`docs/ML_INTERFACE.md` section 3), unchanged.

| `name` | Content type |
|---|---|
| `head.glb` | `model/gltf-binary` |
| `head.obj`, `head.mtl` | `text/plain` (the MTL names `texture.png`, which sits in the same URL folder) |
| `texture.png` | `image/png` |
| `tools.json`, `landmarks.json`, `views.json`, `report.json` | `application/json` |

Every file answer carries `Cache-Control: no-store`, so a shared device keeps no face data.

### 3.5 Export

`POST /api/v1/jobs/{id}/export`. Request schema: `api_export.schema.json`. `changes` is the web app's
changes list (`changes.schema.json`).

```json
{"format": "obj", "changes": {"version": "1.0", "model": "head.glb", "tools_version": "1.0",
  "created_at": "2026-12-06T12:41:00+03:00", "changes": [{"id": "dorsal_hump", "value": -2.0, "unit": "mm"}]}}
```

The answer is `application/zip`, named `noseme-YYYYMMDD-HHMMSS.zip` in `Content-Disposition`:

| `format` | Zip holds |
|---|---|
| `glb` | `head.glb`, `changes.json` |
| `obj` | `head.obj`, `head.mtl`, `texture.png`, `changes.json` |

The model is the unedited one (decision 9). The API checks `changes` against the schema and against this
job's `tools.json`: every `id` must be in it, `unit` must match, `value` must lie within `min` to `max`.
Otherwise 422 `invalid_changes`. The API keeps no copy of the zip.

### 3.6 Delete my data

`DELETE /api/v1/captures/{id}` deletes the inputs and extras, every job of the capture, their results and QC data.
A queued job is dropped. A running job is stopped at its next progress report and its files are deleted
when it stops. From the answer on, the capture and its jobs answer 404.

Captures also expire `NOSEME_RETENTION_H` hours (default 12) after their last change. At the end of the
event, `uv run python -m noseme_api.purge`, run with the API stopped, deletes the folders `captures`, `jobs`
and `fake_cache` under `NOSEME_DATA_DIR` and keeps everything else there, for example the demo head of
section 3.7.

### 3.7 Demo head

`GET /api/v1/demo/{name}`: the head the web app shows before a person's own head exists: the figure on home
and the stills on upload and capture (DECISIONS rows 20 and 27). It is the CC0 synthetic head of row 27, an
invented adult made from MakeHuman's CC0 assets (`docs/LICENSES.md`). It holds no FLAME data and no personal
data. It still stays out of Git and the web bundle (row 27): the API serves it at run time from
`NOSEME_DEMO_DIR`.

| `name` | Content type | What |
|---|---|---|
| `head.glb` | `model/gltf-binary` | The figure, as built by `scripts/export_head_glb.py`. Not like a job's `head.glb`: see below. |
| `hero.png` | `image/png` | Optional. A still of the same figure for a browser without WebGL, transparent background. |

How this `head.glb` differs from a job's `head.glb`:

| Part | Value |
|---|---|
| Meshes | Five: the head mesh (node `head`) and, as its children, the eyes, eyebrows, eyelashes and hair. glTF mesh 0 is not the head. Find the head as the mesh with the nose morph targets. |
| Nose change | Four morph targets on the head mesh, made from MakeHuman's CC0 nose targets: `humpDown`, `humpUp`, `tipUp`, `tipForward`. The build script prints how far each one moves the nose at weight 1.0, in mm. `web/design/drafts/head3d.js` (`loadHeroGLB`) maps the tool values onto them. |
| Frame | Blender's: meters, +Y up, the face toward +Z, the figure at standing height (the head about 1.4 to 1.8 m above the origin). Not the head frame of `docs/ML_INTERFACE.md` section 1. A client scales and centers it itself, as `loadHeroGLB` does. |
| Materials | Its own, with PNG textures inside the file: MakeHuman's CC0 skin, eyes, brows, lashes and hair. It uses `KHR_materials_clearcoat`. |
| Indices | The vertex indices of `tools.json` and `landmarks.json` never apply to it. |

Put the files in only when the web app reads this file as above, finding the head by its morph targets. A web app
that takes mesh 0, as a job's `head.glb` allows, draws the figure wrong, which is worse than no head. Until then,
leave the folder empty: home shows no head. Then, once per machine: build the GLB as the header of
`scripts/export_head_glb.py` says, and copy it into `NOSEME_DEMO_DIR` as `head.glb`. Copy it to a temporary name
in that folder first, then rename it, so no half file is served. A `hero.png` goes in the same way. No restart is
needed: the API reads the files on each request.

At warmup, when either file is missing, the real pipeline calls `noseme_ml.write_demo_head` (issue 158) if
`noseme_ml` has it, and puts in the files it writes. `noseme_ml` has no such function today, so the step above
is the only source. The fake pipeline copies the invented mock head (`outputs/demo/head.glb`, made like a job's
`head.glb`) in as `head.glb` only when no `head.glb` is there, and never a `hero.png`.

A missing file answers 404 `not_found`; the web app then shows no head. The files hold no personal data, so
they may be cached (`Cache-Control: max-age=3600`): after a new file, a browser may show the old one for up to
an hour. Any other `name` is `not_found`.

## 4. Errors

Every error answer has this shape (`api_error.schema.json`). `params` is optional.

```json
{"error": {"code": "file_too_large", "message": "Dosya çok büyük. En fazla 20 MB yükleyebilirsiniz.", "params": {"max_mb": 20}}}
```

### 4.1 Request errors

| HTTP | `code` | `message` |
|---|---|---|
| 404 | `not_found` | `Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.` |
| 409 | `not_ready` | `Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin.` |
| 409 | `job_active` | `Bu fotoğraflar için model zaten hazırlanıyor.` (`params.job_id`) |
| 409 | `job_not_done` | `Model henüz hazır değil.` |
| 413 | `file_too_large` | `Dosya çok büyük. En fazla {max_mb} MB yükleyebilirsiniz.` |
| 415 | `unsupported_file` | Photo: `Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin.` Video: `Bu video açılamadı. MP4 ya da MOV yükleyin.` |
| 422 | `invalid_request` | `İstek geçersiz.` (`params.field`) |
| 422 | `invalid_changes` | `Değişiklik listesi geçersiz.` (`params.detail`, English, for developers) |
| 429 | `queue_full` | `Sistem şu an dolu. Biraz sonra tekrar deneyin.` (header `Retry-After` in seconds) |
| 500 | `internal` | `Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.` |

### 4.2 Job errors (`job.error.code`)

| `code` | When | `message` |
|---|---|---|
| `photo_rejected` | The ML raised `PhotoRejected` | The first `error` warning's text from the QC report |
| `reconstruction_failed` | The ML raised `ReconstructionError` | The ML's Turkish message |
| `timeout` | Longer than `NOSEME_JOB_TIMEOUT_S` | `Model {minutes} dakikada hazırlanamadı. Lütfen tekrar deneyin.` |
| `internal` | Anything else | `Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.` |

Logs never hold an input, a file name from the user, or a QC value tied to a person; only ids, codes and times.

## 5. Settings

All settings come from the environment (`.env` is never committed).

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Listen on `0.0.0.0:$PORT` |
| `NOSEME_PIPELINE` | `real` | `real` or `fake`. The fake one needs no GPU and no `noseme_ml`. |
| `NOSEME_FAKE_SECONDS` | `6` | How long a fake job takes, so the progress screen can be tested |
| `NOSEME_DATA_DIR` | `data` | Inputs and results. Gitignored. |
| `NOSEME_PHOTO_MAX_MB` | `20` | Largest photo. Keep the four limits at or below `docs/ML_INTERFACE.md` section 2. |
| `NOSEME_VIDEO_MAX_MB` | `100` | Largest video |
| `NOSEME_VIDEO_MAX_S` | `15` | Longest video, for the web app's clip control |
| `NOSEME_POLL_MS` | `500` | Poll interval the web app should use |
| `NOSEME_JOB_TIMEOUT_S` | `600` | Job time limit |
| `NOSEME_QUEUE_MAX` | `4` | Waiting jobs before `queue_full` |
| `NOSEME_CAPTURES_MAX` | `50` | Stored captures before `queue_full` |
| `NOSEME_RETENTION_H` | `12` | Hours until an untouched capture is deleted |
| `NOSEME_DEMO_DIR` | `$NOSEME_DATA_DIR/demo` | The demo head files of section 3.7. Never deleted by retention. |
| `NOSEME_WEB_DIST` | `web/dist` | Built web app served at `/`, if the folder exists |
| `NOSEME_CORS_ORIGINS` | empty | Comma-separated origins for development, for example `http://localhost:5173` |
