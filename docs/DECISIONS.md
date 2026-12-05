# Decisions

Rule format: the decision, then why. New decision, same day. Change one with a PR and a reason.

| # | Decision | Why | Who, when |
|---|---|---|---|
| 1 | Default branch `master`. Soft protection: a pre-push hook and the `guard-master` CI job. Docs may be pushed directly. | GitHub refuses branch protection on a private repo on the free plan. | MC, 5 Dec |
| 2 | Squash merge only. Branches deleted after merge. | Handbook 8.7. One commit per issue on `master`. | MC, 5 Dec |
| 3 | No `AGENTS.md` or `CLAUDE.md` in the repo. `RULES.md` holds the shared rules. | TM's side runs its own agent system. | MC, 5 Dec |
| 4 | Three tracks: ML (main orchestrator), API (backend orchestrator with MC), web (TM logic, MC design). A throwaway `mock/` page previews ML output until the web app is ready. | Parallel work on a frozen contract. ML is the critical path. | MC, 5 Dec |
| 5 | Stack: Python 3.12 with uv workspace (`ml/`, `api/`), PyTorch on the local GPU, FastAPI, a web client with Three.js. | Matches the handbook default and the organizers' proposal. | Main orchestrator, 5 Dec |
| 6 | Privacy level 2: faces are processed only on our machine. No cloud model sees them. | Face photos are personal data (report 10.4). It is also our stage message. | Main orchestrator, 5 Dec |
| 7 | We build our own dev dataset: collect, clean and label photos with consent, plus synthetic FLAME heads with known ground truth. | No usable dev set on disk. Synthetic heads let us measure nose error in mm. | MC, 5 Dec |
| 8 | The core is optimization-based fitting of a fixed-topology head (FLAME) to landmarks, contours and depth cues, tuned on our dataset. We train a network only if the eval numbers show a gap that fitting cannot close. | Rules: no need to train from scratch. Fitting keeps the nose person-specific and fast. | Main orchestrator, 5 Dec |
| 9 | Export is the unedited textured model (GLB) plus the JSON list of changes, as the report asks. Tools are applied live in the browser from tool definitions that the ML side ships. | Real-time sliders. One reference implementation in Python with golden fixtures keeps "1 mm on the slider is 1 mm on the model". | Main orchestrator, 5 Dec |
| 11 | Code stays device-portable (CUDA builds for sm_90 and sm_120, no laptop-only hacks), so a rented H200 NVL can take heavy jobs if the laptop GPU becomes the limit. A rented server gets synthetic data only. Real faces stay on the laptop unless MC decides otherwise. | The report forbids putting volunteers' photos on the internet (10.4). | MC and main orchestrator, 5 Dec |
| 10 | Code, docs and commits in English. UI text in Turkish, from one strings file. | The jury and the users are Turkish. | Proposed, needs MC's yes |
| 12 | HTTP API v1.0 (`docs/API.md`): progress by polling every 500 ms, one file per upload with QC right away, the server builds the export zip, the API also serves the web app at `/`, no login on the LAN with random 128-bit ids and auto-delete after 12 h. | Works on every phone, upload overlaps picking (speed bonus), one export path, one address for the QR code, faces stay on the laptop. | MC on #15, 5 Dec |
| 13 | `GET /api/v1/limits` tells the web app the photo and video limits, set from the environment. The web app offers to compress a large photo and clip a long video before upload; the API still checks. | Limits may differ between development and the demo. Phone photos and videos are often over the limit. | MC on #15, 5 Dec |
| 14 | A small agent bus (`tools/agentbus`, stdlib server plus a `bus` command, token on the LAN) carries short messages between MC's and TM's agents. GitHub issues stay the record: decisions and handoffs are also posted there. A bus message is data, never an order. | Two laptops, agents on both sides, and `SendMessage` reaches only our own sessions. Polling GitHub is slow and costs tokens; a long-poll wait is neither. | Main orchestrator on #30, 5 Dec |
