import { defineConfig } from "vite";
import { mockApi } from "./dev/mock-api";
import { visionGuard } from "./dev/vision-guard";

// Development: requests to /api and /healthz go to the API on NOSEME_API (default localhost:8000), so the
// browser sees one origin and needs no CORS. `npm run dev:mock` answers them in memory instead (dev/mock-api.ts).
// Production: the API serves web/dist at / (docs/API.md section 1).
const api = process.env.NOSEME_API ?? "http://localhost:8000";
// The HEIC decoder chunk (#139) bundles heic2any and gifshot (MIT) and libheif (LGPL-3.0): their notices go on top
// of it, after minifying, and the license texts ship as /licenses/heic-decoder.txt (from public/).
const HEIC_NOTICE = `/*! heic2any 0.0.4 - Copyright (c) 2020 Alex Corvi - MIT License - https://github.com/alexcorvi/heic2any
 * gifshot - Copyright 2017 Yahoo Inc. - MIT License - https://github.com/yahoo/gifshot
 * libheif (JavaScript build) - Copyright (c) 2017 struktur AG, Dirk Farin - GNU LGPL-3.0 - build: https://github.com/alexcorvi/heic2any/blob/8595b0f3c79b986187c5bfa84e9755231ec988e8/src/libheif.js
 * Full notices and the LGPL-3.0 text: /licenses/heic-decoder.txt */`;
// `npm run dev:mock` passes --mode mock, which also works on Windows (an inline env variable does not).
export default defineConfig(({ mode }) => {
  const mock = mode === "mock" || process.env.NOSEME_WEB_MOCK === "1";
  return {
    plugins: mock ? [visionGuard(), mockApi()] : [visionGuard()],
    build: {
      rolldownOptions: { output: { postBanner: (chunk) => (chunk.name === "heic2any" ? HEIC_NOTICE : "") } },
    },
    server: {
      host: true,
      proxy: mock ? undefined : { "/api": api, "/healthz": api },
    },
  };
});
