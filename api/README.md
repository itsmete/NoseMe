# NoseMe API

The HTTP service of NoseMe. A phone or the web app uploads three photos. The service builds a textured 3D
head from them in a background job. The web app then shows the head and downloads the edited result.
The rules of the service are in `docs/API.md`. This file says how to run and test it.

## Run it

With the fake pipeline. It needs no GPU and no models: a job copies a ready-made head after a few seconds.
Use it to work on the web app.

```bash
uv sync --all-packages
NOSEME_PIPELINE=fake uv run python -m noseme_api
```

With the real pipeline. It needs the GPU and the models in `assets/` (see the root `README.md`).

```bash
uv sync --all-packages --extra cu130
uv run python -m noseme_api
```

The server listens on `0.0.0.0` and port 8000, so a phone on the same Wi-Fi opens
`http://<laptop address>:8000`. Set another port with `PORT`.

All other settings come from `NOSEME_*` environment variables. Names, defaults and meaning:
`docs/API.md` section 5.

## Serve the web app

Run `npm run build` in `web/`. The API then serves `web/dist` at `/`, so the demo has one address and needs no
CORS. A request for an unknown path still gets the JSON error, never a page. Use `NOSEME_WEB_DIST` for another
folder. A relative path starts at the folder you start the server in. If the folder does not exist, the API
runs without the web app.

## Develop the web app

Run `npm run dev` in `web/`. Vite's proxy (`web/vite.config.ts`) sends `/api` and `/healthz` to the API on
`http://localhost:8000`, so the browser sees one address. If the web app has to call the API from another
address, list that address in `NOSEME_CORS_ORIGINS`, separated by commas, for example `http://localhost:5173`.
Without it the API sends no CORS headers.

## Data

Uploads and results live in `data/` (`NOSEME_DATA_DIR`). They hold face photos and heads made from them.
Never commit or share them. Captures are deleted 12 hours after their last change (`NOSEME_RETENTION_H`).
At the end of the event, stop the API, then run `uv run python -m noseme_api.purge`. It deletes the folders
`captures`, `jobs` and `fake_cache` in the data folder and keeps the rest.

The demo head of home is not made by the API: copy the CC0 head into `data/demo/` (`NOSEME_DEMO_DIR`) as
`head.glb`, once per machine, and only after the web app can read it. How, and what the file holds:
`docs/API.md` section 3.7.

## Tests

```bash
uv run pytest -q -m "not gpu and not assets" api/tests
```
