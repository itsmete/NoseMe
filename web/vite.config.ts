import { defineConfig } from "vite";

// Development: requests to /api and /healthz go to the API on NOSEME_API (default localhost:8000), so the
// browser sees one origin and needs no CORS. Production: the API serves web/dist at / (docs/API.md section 1).
const api = process.env.NOSEME_API ?? "http://localhost:8000";

export default defineConfig({
  server: {
    host: true,
    proxy: { "/api": api, "/healthz": api },
  },
});
