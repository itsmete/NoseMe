import { defineConfig } from "vite";
import { mockApi } from "./dev/mock-api";
import { visionGuard } from "./dev/vision-guard";

// Development: requests to /api and /healthz go to the API on NOSEME_API (default localhost:8000), so the
// browser sees one origin and needs no CORS. `npm run dev:mock` answers them in memory instead (dev/mock-api.ts).
// Production: the API serves web/dist at / (docs/API.md section 1).
const api = process.env.NOSEME_API ?? "http://localhost:8000";
// `npm run dev:mock` passes --mode mock, which also works on Windows (an inline env variable does not).
export default defineConfig(({ mode }) => {
  const mock = mode === "mock" || process.env.NOSEME_WEB_MOCK === "1";
  return {
    plugins: mock ? [visionGuard(), mockApi()] : [visionGuard()],
    server: {
      host: true,
      proxy: mock ? undefined : { "/api": api, "/healthz": api },
    },
  };
});
