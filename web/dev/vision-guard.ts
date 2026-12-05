// The MediaPipe files under /vision/ come from `npm run vision` (scripts/fetch-vision.mjs) and are not in Git. Without
// them Vite's dev and preview servers answer index.html with 200, and the photo checks fail without a word (#208).
// This plugin answers a missing /vision/ file with a plain 404 that names the fix, and warns at build time.
import { existsSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { join, posix } from "node:path";
import type { Plugin } from "vite";

export const FIX = "run `npm run vision` in web/ (see web/README.md)";

/** The /vision/ file a request asks for, relative to the served folder; null for other paths or a path that climbs out. */
export function visionFile(url: string): string | null {
  let path: string;
  try { path = decodeURIComponent(url.split("?")[0]!); } catch { return null; } // a broken escape: Vite answers it
  if (!path.startsWith("/vision/")) return null;
  const rel = posix.normalize(path.slice(1));
  return rel.startsWith("vision/") && !rel.includes("..") ? rel : null;
}

function guard(root: () => string) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rel = visionFile(req.url ?? "");
    if (!rel || existsSync(join(root(), rel))) return next();
    res.statusCode = 404;
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.end(`Missing /${rel}: ${FIX}\n`);
  };
}

export function visionGuard(): Plugin {
  let publicDir = "", outDir = "";
  return {
    name: "noseme-vision-guard",
    configResolved(config) {
      publicDir = config.publicDir;
      outDir = join(config.root, config.build.outDir);
    },
    configureServer(server) { server.middlewares.use(guard(() => publicDir)); },
    configurePreviewServer(server) { server.middlewares.use(guard(() => outDir)); },
    buildStart() {
      if (!existsSync(join(publicDir, "vision", "face_landmarker.task"))) this.warn(`no vision model in public/vision/: ${FIX}`);
    },
  };
}
