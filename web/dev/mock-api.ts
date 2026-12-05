// Temporary: remove when #57 is merged and `npm run dev` can use the real API (NOSEME_API=...).
// In-memory stand-in for docs/API.md v1.0, for `npm run dev:mock` until the real API (#16) has captures and jobs.
// Development only: never built into web/dist. Keeps no file content, only type and size.
// Test hooks by file name: "blur" gives a blurry warning, "pose" a wrong_pose error, "fail" a failed job.
// Extras (docs/API.md, #265) by file name: "noface" gives extra_no_face, "dup" extra_duplicate (so does the same size
// as an earlier extra), "below" a photo from below (pitch 35°), "noqc" no QC entry at all (real mode before #249 C),
// "noangle" angle_unknown. Any other gets a yaw from its size, -60° to 60°.
// Result files (#18) come from outputs/demo/, the invented head of `python3 mock/make_demo.py`, for every done
// job and for the job id "demo" (dev/viewer.html). Temporary too: until the backend posts "jobs live".
import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { crc32 } from "node:zlib";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
import type { Capture, Job, QcWarning, Slot, Stage } from "../src/types";
import { REQUIRED_SLOTS, SLOTS } from "../src/types";

const MB = 1024 * 1024;
const limits = {
  photo: { max_bytes: 20 * MB, types: ["image/jpeg", "image/png", "image/heic"] },
  video: { max_bytes: 100 * MB, max_seconds: 15, types: ["video/mp4", "video/quicktime"] },
  job_timeout_s: 600,
  poll_ms: 500,
};
const FAKE_MS = 6000;
const weights: [Stage, number, string][] = [
  ["qc", 0.05, "Fotoğraflar kontrol ediliyor"],
  ["landmarks", 0.05, "Yüz noktaları bulunuyor"],
  ["fit", 0.35, "Kafa modeli oturtuluyor"],
  ["nose", 0.2, "Burun kişiye uyarlanıyor"],
  ["texture", 0.2, "Ten dokusu giydiriliyor"],
  ["tools", 0.1, "Burun araçları hazırlanıyor"],
  ["export", 0.05, "Model kaydediliyor"],
];
// What the user reads for {view} in missing_photo: the same words as VIEW_LABEL in ml/src/noseme_ml/qc/messages.py.
const VIEW_LABEL: Record<string, string> = {
  front: "ön", right45: "sağ çapraz (45°)", left45: "sol çapraz (45°)", right90: "sağ profil", left90: "sol profil",
};
const FILES = ["head.glb", "head.obj", "head.mtl", "texture.png", "tools.json", "landmarks.json", "views.json", "report.json"];

const id = () => randomBytes(16).toString("base64url");
const now = () => new Date().toISOString();
type MockCapture = Capture & { names: Partial<Record<Slot, string>>; extraNames: Record<string, string> };
const captures = new Map<string, MockCapture>();
const jobs = new Map<string, { job: Job; start: number; fail: boolean }>();

function qc(c: MockCapture) {
  const warnings: QcWarning[] = [];
  for (const s of REQUIRED_SLOTS)
    if (!c.inputs[s]) warnings.push({ code: "missing_photo", severity: "error", view: s, message: `Zorunlu fotoğraf eksik: ${VIEW_LABEL[s]}.`, params: { view: s } });
  for (const [s, name = ""] of Object.entries(c.names) as [Slot, string][]) {
    if (name.includes("blur")) warnings.push({ code: "blurry", severity: "warning", view: s, message: "Fotoğraf bulanık. Daha net bir fotoğraf sonucu iyileştirir." });
    if (name.includes("pose")) warnings.push({ code: "wrong_pose", severity: "error", view: s, message: "Bu fotoğraftaki baş açısı 8°. Bu alan için yaklaşık 45° gerekli.", params: { measured: 8, expected: 45 } });
  }
  const photos: NonNullable<Capture["qc"]>["photos"] = SLOTS.filter((s) => c.inputs[s]).map((view) => ({ view, face_found: true }));
  (c.extras ?? []).forEach((x, i) => {
    const name = c.extraNames[x.id] ?? "", dup = name.includes("dup") || c.extras!.slice(0, i).some((e) => e.bytes === x.bytes);
    if (name.includes("noface")) {
      photos.push({ view: "extra", extra_index: i, face_found: false });
      warnings.push({ code: "extra_no_face", severity: "warning", view: "extra", extra_index: i, message: "Bu ek fotoğrafta yüz ya da baş açısı bulunamadı. Fotoğraf kullanılmadı." });
      return;
    }
    if (name.includes("noqc")) return; // real mode before #249 C: QC has no entry for this extra
    if (name.includes("noangle")) {
      photos.push({ view: "extra", extra_index: i, face_found: true });
      warnings.push({ code: "angle_unknown", severity: "warning", view: "extra", extra_index: i, message: "Bu ek fotoğrafta baş açısı ölçülemedi." });
      return;
    }
    const below = name.includes("below");
    photos.push({ view: "extra", extra_index: i, face_found: true, yaw_deg: below ? 5 : (x.bytes % 121) - 60, pitch_deg: below ? 35 : 3, roll_deg: 0 });
    if (dup) warnings.push({ code: "extra_duplicate", severity: "warning", view: "extra", extra_index: i, message: "Bu ek fotoğraf başka bir fotoğrafla neredeyse aynı. Kullanılmadı." });
  });
  c.qc = { version: "1.0", ok: !warnings.some((w) => w.severity === "error"), photos, warnings };
  c.ready = c.qc.ok;
}

function jobView(j: { job: Job; start: number; fail: boolean }): Job {
  const job = j.job;
  if (job.status === "done" || job.status === "failed") return job;
  const elapsed = Date.now() - j.start;
  let p = Math.min(1, elapsed / FAKE_MS);
  if (j.fail && p >= 0.3) {
    Object.assign(job, { status: "failed", finished_at: now(), elapsed_ms: elapsed, error: { code: "reconstruction_failed", stage: "fit", message: "Kafa modeli fotoğraflara oturtulamadı." } });
    return job;
  }
  let acc = 0;
  for (const [stage, w, message] of weights) {
    if (p < acc + w || stage === "export") Object.assign(job, { stage, message, stage_progress: Math.min(1, (p - acc) / w) });
    if (p < acc + w) break;
    acc += w;
  }
  Object.assign(job, { status: "running", progress: p, elapsed_ms: elapsed, started_at: job.created_at });
  if (p >= 1) Object.assign(job, { status: "done", stage: null, stage_progress: null, message: "Model hazır.", finished_at: now(), files: Object.fromEntries(FILES.map((f) => [f, `/api/v1/jobs/${job.id}/files/${f}`])) });
  return job;
}

const err = (code: string, message: string) => ({ error: { code, message } });
const notFound = err("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.");
const TYPES: Record<string, string> = { glb: "model/gltf-binary", json: "application/json", png: "image/png" };
let demoDir = "";

async function demoFile(name: string): Promise<[number, unknown, string?]> {
  try {
    return [200, await readFile(resolve(demoDir, "../demo_head", name)), TYPES[name.split(".").pop()!]];
  } catch {
    return [404, notFound];
  }
}

async function resultFile(jobId: string, name: string): Promise<[number, unknown, string?]> {
  const j = jobs.get(jobId);
  if (jobId !== "demo" && (!j || !captures.has(j.job.capture_id))) return [404, notFound];
  if (j && jobView(j).status !== "done") return [409, err("job_not_done", "Model henüz hazır değil.")];
  if (!FILES.includes(name)) return [404, notFound];
  try {
    return [200, await readFile(resolve(demoDir, name)), TYPES[name.split(".").pop()!] ?? "text/plain"];
  } catch {
    console.warn(`[mock-api] ${name} missing in ${demoDir}: run python3 mock/make_demo.py`);
    return [404, notFound];
  }
}

/** A zip with stored (not compressed) entries: enough for the mock export. */
function zip(entries: [string, Buffer][]): Buffer {
  const parts: Buffer[] = [];
  const dir: Buffer[] = [];
  let offset = 0;
  for (const [name, data] of entries) {
    const n = Buffer.from(name);
    const head = Buffer.alloc(30);
    head.writeUInt32LE(0x04034b50, 0); head.writeUInt16LE(20, 4); head.writeUInt32LE(crc32(data), 14);
    head.writeUInt32LE(data.length, 18); head.writeUInt32LE(data.length, 22); head.writeUInt16LE(n.length, 26);
    const cd = Buffer.alloc(46);
    cd.writeUInt32LE(0x02014b50, 0); cd.writeUInt16LE(20, 4); cd.writeUInt16LE(20, 6); cd.writeUInt32LE(crc32(data), 16);
    cd.writeUInt32LE(data.length, 20); cd.writeUInt32LE(data.length, 24); cd.writeUInt16LE(n.length, 28); cd.writeUInt32LE(offset, 42);
    parts.push(head, n, data);
    dir.push(cd, n);
    offset += 30 + n.length + data.length;
  }
  const size = dir.reduce((a, b) => a + b.length, 0);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries.length, 8); end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(size, 12); end.writeUInt32LE(offset, 16);
  return Buffer.concat([...parts, ...dir, end]);
}

/** POST /export (API.md 3.5): checks the changes against tools.json like the API, then zips the demo files. */
async function exportZip(req: IncomingMessage, jobId: string): Promise<[number, unknown, string?]> {
  const gate = await resultFile(jobId, "tools.json");
  if (gate[0] !== 200) return gate;
  const chunks: Buffer[] = [];
  for await (const ch of req) chunks.push(ch as Buffer);
  const body = JSON.parse(Buffer.concat(chunks).toString() || "null");
  const tools: { id: string; unit: string; min: number; max: number }[] = JSON.parse(String(gate[1])).tools;
  const ok = body && ["glb", "obj"].includes(body.format) && Array.isArray(body.changes?.changes) && body.changes.changes.every(
    (c: { id: string; value: number; unit: string }) => tools.some((t) => t.id === c.id && t.unit === c.unit && c.value >= t.min && c.value <= t.max));
  if (!ok) return [422, err("invalid_changes", "Değişiklik listesi geçersiz.")];
  const names = body.format === "glb" ? ["head.glb"] : ["head.obj", "head.mtl", "texture.png"];
  const files: [string, Buffer][] = [];
  for (const n of names) {
    const f = await resultFile(jobId, n);
    if (f[0] !== 200) return f; // like the API: no zip without its model (mock/make_demo.py writes no OBJ yet)
    files.push([n, f[1] as Buffer]);
  }
  files.push(["changes.json", Buffer.from(JSON.stringify(body.changes, null, 2))]);
  return [200, zip(files), "application/zip"];
}

async function formFile(req: IncomingMessage) {
  const chunks: Buffer[] = [];
  for await (const ch of req) chunks.push(ch as Buffer);
  const form = await new Response(Buffer.concat(chunks), { headers: { "content-type": req.headers["content-type"] ?? "" } }).formData();
  const file = form.get("file");
  return file instanceof File ? file : null;
}

// Extra photos (docs/API.md, #265): POST adds one (201, Location names it), DELETE removes one by id.
async function extras(req: IncomingMessage, captureId: string, extraId?: string): Promise<[number, unknown, string?, string?]> {
  const c = captures.get(captureId);
  if (!c) return [404, err("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.")];
  if (c.job_id && ["queued", "running"].includes(jobView(jobs.get(c.job_id)!).status))
    return [409, err("job_active", "Bu fotoğraflar için model zaten hazırlanıyor.")];
  const list = (c.extras ??= []);
  if (extraId && req.method === "DELETE") {
    const i = list.findIndex((x) => x.id === extraId);
    if (i < 0) return [404, err("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.")];
    list.splice(i, 1);
    delete c.extraNames[extraId];
    qc(c);
    return [200, c];
  }
  if (extraId || req.method !== "POST") return [422, err("invalid_request", "İstek geçersiz.")];
  const file = await formFile(req);
  if (!file) return [422, err("invalid_request", "İstek geçersiz.")];
  if (file.size > limits.photo.max_bytes) return [413, err("file_too_large", `Dosya çok büyük. En fazla ${limits.photo.max_bytes / MB} MB yükleyebilirsiniz.`)];
  if (!limits.photo.types.includes(file.type)) return [415, err("unsupported_file", "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin.")];
  const x = { id: id(), type: file.type, bytes: file.size, uploaded_at: now() };
  list.push(x);
  c.extraNames[x.id] = file.name.toLowerCase();
  qc(c);
  return [201, c, undefined, `/api/v1/captures/${c.id}/extras/${x.id}`];
}

async function handle(req: IncomingMessage, url: string): Promise<[number, unknown, string?, string?]> {
  const m = req.method;
  if (url === "/healthz") return [200, { status: "ok", api_version: "1.0", pipeline: "fake", ready: true, queue: { running: 0, waiting: 0 } }];
  if (url === "/api/v1/limits") return [200, limits];
  if (url === "/api/v1/captures" && m === "POST") {
    const inputs = Object.fromEntries(SLOTS.map((s) => [s, null])) as Capture["inputs"];
    const c: MockCapture = { id: id(), created_at: now(), inputs, extras: [], qc: null, ready: false, job_id: null, names: {}, extraNames: {} };
    captures.set(c.id, c);
    return [201, c];
  }
  const x = url.match(/^\/api\/v1\/captures\/([\w-]{22})\/extras(?:\/([\w-]{22}))?$/);
  if (x) return extras(req, x[1], x[2]);
  let r = url.match(/^\/api\/v1\/captures\/([\w-]{22})(?:\/(inputs\/(\w+)|jobs))?$/);
  if (r) {
    const c = captures.get(r[1]);
    if (!c) return [404, err("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.")];
    const active = c.job_id && ["queued", "running"].includes(jobView(jobs.get(c.job_id)!).status);
    if (!r[2] && m === "GET") return [200, c];
    if (!r[2] && m === "DELETE") { captures.delete(c.id); return [204, null]; }
    if (r[3]) {
      const slot = r[3] as Slot;
      if (!SLOTS.includes(slot)) return [422, err("invalid_request", "İstek geçersiz.")];
      if (active) return [409, err("job_active", "Bu fotoğraflar için model zaten hazırlanıyor.")];
      if (m === "DELETE") { c.inputs[slot] = null; delete c.names[slot]; qc(c); return [200, c]; }
      const file = await formFile(req);
      if (!file) return [422, err("invalid_request", "İstek geçersiz.")];
      const lim = slot === "video" ? limits.video : limits.photo;
      if (file.size > lim.max_bytes) return [413, err("file_too_large", `Dosya çok büyük. En fazla ${lim.max_bytes / MB} MB yükleyebilirsiniz.`)];
      if (!lim.types.includes(file.type)) return [415, err("unsupported_file", slot === "video" ? "Bu video açılamadı. MP4 ya da MOV yükleyin." : "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin.")];
      c.inputs[slot] = { type: file.type, bytes: file.size, uploaded_at: now() };
      c.names[slot] = file.name.toLowerCase();
      qc(c);
      return [200, c];
    }
    if (r[2] === "jobs" && m === "POST") {
      if (active) return [409, err("job_active", "Bu fotoğraflar için model zaten hazırlanıyor.")];
      if (!c.ready) return [409, err("not_ready", "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin.")];
      const job: Job = { id: id(), capture_id: c.id, status: "queued", queue_position: 1, stage: null, stage_progress: null, progress: 0, message: "Sırada bekliyor. Sıranız: 1.", created_at: now(), started_at: null, finished_at: null, elapsed_ms: 0, error: null, files: null };
      jobs.set(job.id, { job, start: Date.now() + 1000, fail: Object.values(c.names).some((n) => n?.includes("fail")) });
      c.job_id = job.id;
      return [202, job];
    }
  }
  // Demo head (API.md 3.7, DECISIONS row 27): the CC0 head and its still from outputs/demo_head/ when built there
  // (scripts/export_head_glb.py <assets> outputs/demo_head), else 404 and the pages keep their silhouettes.
  r = url.match(/^\/api\/v1\/demo\/(head\.glb|hero\.png)$/);
  if (r && m === "GET") return demoFile(r[1]);
  r = url.match(/^\/api\/v1\/jobs\/([\w-]{22}|demo)\/files\/([\w.]+)$/);
  if (r && m === "GET") return resultFile(r[1], r[2]);
  r = url.match(/^\/api\/v1\/jobs\/([\w-]{22}|demo)\/export$/);
  if (r && m === "POST") return exportZip(req, r[1]);
  r = url.match(/^\/api\/v1\/jobs\/([\w-]{22})$/);
  if (r && m === "GET") {
    const j = jobs.get(r[1]);
    if (!j || !captures.has(j.job.capture_id)) return [404, err("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.")];
    if (Date.now() < j.start) return [200, { ...j.job, elapsed_ms: Date.now() - j.start + 1000 }];
    return [200, jobView(j)];
  }
  return [422, err("invalid_request", "İstek geçersiz.")];
}

export function mockApi(): Plugin {
  return {
    name: "noseme-mock-api",
    configureServer(server) {
      demoDir = resolve(server.config.root, "../outputs/demo");
      server.middlewares.use(async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
        const url = (req.url ?? "").split("?")[0];
        if (!url.startsWith("/api/") && url !== "/healthz") return next();
        const [status, body, type, location] = await handle(req, url);
        res.statusCode = status;
        if (location) res.setHeader("Location", location);
        res.setHeader("Cache-Control", "no-store");
        if (body === null) return void res.end();
        res.setHeader("Content-Type", type ?? "application/json");
        if (type === "application/zip") res.setHeader("Content-Disposition", 'attachment; filename="noseme-mock.zip"');
        res.end(type ? (body as Buffer) : JSON.stringify(body));
      });
    },
  };
}
