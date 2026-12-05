# NoseMe web app

The product web app: upload, processing, editor, compare, sheet and export. Plain TypeScript with Vite and three.js.
The API contract is `docs/API.md`; the design source is `web/design/` (read only at build time by people, never
loaded by the app).

## How to run

Node 24 or newer, from this folder:

1. `npm ci`
2. `npm run vision` (once per clone). It copies the MediaPipe runtime from `node_modules` and downloads the face
   model (`face_landmarker.task`, checked by its sha256 from `scripts/fetch_assets.sh`) into `public/vision/`,
   which Git ignores. The in-browser photo checks need it. Without it the dev and preview servers answer
   `/vision/…` with a 404 that says to run this step, the browser console says the same, and `npm run build`
   warns.
3. One of:
   - `npm run dev`: the app on <http://localhost:5173>, with `/api` and `/healthz` sent to the API on
     `NOSEME_API` (default `http://localhost:8000`).
   - `npm run dev:mock`: the same app with an in-memory mock API (`dev/mock-api.ts`). It serves the invented demo
     head from `outputs/demo/`, made by `python mock/make_demo.py` at the repo root. A photo whose file name holds
     `blur`, `pose` or `fail` gives a warning, an error or a failed job.
   - `npm run build`: type check and build into `dist/`, which the API serves at `/` (`api/README.md`).

## Checks

`npx tsc --noEmit`, `npx vitest run` and `npm run build`; CI runs the same. Tests run without a DOM and without
faces, so screen decisions live in pure functions next to their `*.test.ts`.
