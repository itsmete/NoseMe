# Test-day rehearsal

A proposal for 6 Dec, 12:15 to 13:00. The runbook itself belongs to MC in #20. Issue #167.

## Run the rehearsal script

`e2e/rehearsal.py` drives the API like the web app does, for N captures in a row: create, upload
`front`, `right45`, `left45`, start the job, poll at `poll_ms`, download every file in `job.files`, export a
GLB with one change, delete the capture. It prints one row per capture and min, median, max.

```bash
NOSEME_PIPELINE=fake PORT=8167 NOSEME_DATA_DIR=runs/api-data uv run python -m noseme_api   # terminal 1
uv run python e2e/rehearsal.py --base-url http://127.0.0.1:8167 --captures 3              # terminal 2
```

| Option | Default | Meaning |
|---|---|---|
| `--base-url` | `http://127.0.0.1:8000` | The API |
| `--captures` | 3 | Captures in a row, like Kişi 1 to 3 |
| `--photos DIR` | none | `DIR/s01/front.jpg`, `right45.jpg`, `left45.jpg`, then `s02`, ... FLAME-only renders, never a real face. Without it the script makes invented images, which only the fake pipeline accepts. |
| `--keep` | off | Keep the captures instead of deleting them |

The headline is **upload -> files ready**: from the first upload byte to the last downloaded file, the
jury's clock (project report 9.4; under 60 s scores). Stage times are what polling sees, so each is
accurate to about `poll_ms`. The `report` line shows `report.json`; the fake pipeline copies a fixed
file, so those numbers are not measured. Exit code 1 when a job fails, runs past `job_timeout_s` or a
step answers an error.

Fake pipeline, Windows laptop with RTX 4050, 5 Dec: 6.2 s per capture warm (6 s of it is the fake job). The
first capture after the API starts took 9.3 s: the fake head is built once (about 3 s) and the first
export takes about 1 s. Do one warm-up capture before 12:30.

## 12:15 to 13:00

Roles are a proposal: **MC** runs the laptop and the pipeline, **TM** runs the web app and the
photos, **DK** keeps the clock, the checklist and the uploads.

| Time | Step | Who | If it fails |
|---|---|---|---|
| 12:15 | `git fetch --tags && git checkout demo-v1`. Check `git describe` says `demo-v1`. | MC | Tag missing: the main orchestrator tags `master` now. Never run untagged code. |
| 12:17 | `uv run python -m noseme_ml.doctor --require-gpu`: `Result: OK`, all assets OK | MC | Asset missing: copy MC's private `assets/` again. GPU not found: reboot, check the driver. |
| 12:19 | Start the API: `NOSEME_PIPELINE=real uv run python -m noseme_api`. The web app is `web/dist`, served at `/` (build it before 12:15). | MC | Port busy: `PORT=8001`. Web app missing: `npm run build` in `web/`. |
| 12:21 | `curl localhost:8000/healthz` until `"ready": true` | DK | Not ready by 12:25: restart the API once. Still not: MC decides. |
| 12:23 | One warm-up capture with a FLAME render, then delete it in the app | TM | Fails: read the API log, retry once, tell MC |
| 12:27 | Screen recording on, clock visible on screen (full screen, system clock shown) | DK | Recorder fails: phone filming the screen and clock |
| 12:30 | Hidden set arrives. Code is frozen. | all | - |
| 12:30 | **Kişi 1** (mandatory): upload 3 photos, wait for the model. Limit 10 minutes or zero points. Say the time aloud at upload and at model on screen. | TM, DK clocks | QC rejects a photo: read the message, fix what it names if the event rules allow, re-upload. Job fails: start again once. At 12:37 without a model: restart the API and retry. |
| 12:35 | Edit Kişi 1's nose, compare, export GLB + changes JSON | TM | Export fails: save `head.glb` from the job files and write the changes by hand |
| 12:38 | **Kişi 2** (+5): same steps, same 10-minute limit | TM | Skip after 10 minutes, go to Kişi 3 |
| 12:46 | **Kişi 3** (+5): same steps | TM | Skip after 10 minutes |
| 12:54 | Stop the recording. Upload recording, GLBs and changes JSONs to the organizers' panel. | DK | Panel slow: start the upload with the recording first, the models after |
| 13:00 | Delivery deadline | DK | - |
| after 13:00 | Stop the API. `uv run python -m noseme_api.purge`. Delete the photos and the exported files from the laptop and the phone (RULES.md 5). | MC | Purge fails: delete `data/captures`, `data/jobs`, `data/fake_cache` by hand |

## Facts this plan rests on

- Report 10.2: code frozen at 12:30; the test production 12:30 to 13:00 is recorded with a visible clock;
  the recording is delivered at 13:00. Each person's model must come out within 10 minutes.
- Kişi 1 is mandatory. Kişi 2 and 3 give +5 each.
- `NOSEME_JOB_TIMEOUT_S` is 600 s, the same 10 minutes: a job over it fails with `timeout`.
- Report 9.4: upload to editable model on screen under 60 s gives +20. Measure it with
  `e2e/rehearsal.py` on the real pipeline before 12:15.
