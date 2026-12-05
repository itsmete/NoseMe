// Puts the MediaPipe wasm and the face model under public/vision/, so the web app works offline.
// Same model file and checksum as scripts/fetch_assets.sh at the repo root.
import { createHash } from "node:crypto";
import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(web, "public", "vision");
const url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const rootScript = await readFile(join(web, "..", "scripts", "fetch_assets.sh"), "utf8");
const expected = rootScript.slice(rootScript.indexOf("fetch mediapipe/face_landmarker.task")).match(/[0-9a-f]{64}/)?.[0];
if (!expected) throw new Error("no checksum for face_landmarker.task in scripts/fetch_assets.sh");

await mkdir(out, { recursive: true });
await cp(join(web, "node_modules", "@mediapipe", "tasks-vision", "wasm"), join(out, "wasm"), { recursive: true });
const sha = (data) => createHash("sha256").update(data).digest("hex");
const target = join(out, "face_landmarker.task");
let model = await readFile(target).catch(() => null);
if (!model || sha(model) !== expected) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`download failed: ${response.status}`);
  model = Buffer.from(await response.arrayBuffer());
  if (sha(model) !== expected) throw new Error("sha256 mismatch for face_landmarker.task");
  await writeFile(target, model);
}
console.log(`vision files ready in ${out}`);
