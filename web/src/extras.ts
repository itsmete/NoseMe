// Extra photos from any angle (DECISIONS row 25, #249 E): the decisions behind each extra's tile, kept pure so they
// can be tested alone. The endpoints are in docs/API.md (#265); `setExtrasApi` is the one seam for them.
import { t } from "./strings";
import type { Capture, QcReport } from "./types";

/** Within this many degrees of yaw an extra is "Önden" (main on the bus, #249). */
export const FRONT_DEG = 7;
/** From below (MC, bus #565): qc.json pitch_deg at least this (nose up, camera below) and |yaw| at most BELOW_YAW. */
export const BELOW_PITCH = 25;
export const BELOW_YAW = 30;

/**
 * The measured angle in words. Contract yaw_deg (docs/ML_INTERFACE.md): 0 in front, negative when the person's right
 * side faces the camera. Null or undefined: no angle was measured. With qc.json's pitch_deg (positive: the nose points
 * up, a camera below) a photo from below is "Alttan"; no pitch falls back to the yaw.
 */
export function angleChip(yaw: number | null | undefined, pitch?: number | null): string {
  if (yaw === null || yaw === undefined || !Number.isFinite(yaw)) return t.extras.noAngle;
  if (typeof pitch === "number" && pitch >= BELOW_PITCH && Math.abs(yaw) <= BELOW_YAW) return t.extras.below;
  if (Math.abs(yaw) <= FRONT_DEG) return t.extras.front;
  const d = Math.round(Math.abs(yaw));
  return yaw < 0 ? t.extras.right(d) : t.extras.left(d);
}

/** One extra on the screen. `yaw_deg` and `code` come from QC once it has measured the photo. */
export type ExtraState = "uploading" | "checking" | "done";
export interface Extra {
  key: string; // stable on the page, not sent anywhere
  id?: string; // the server's id, set when the add answers; QC is matched through it, never the local order
  file: File | null;
  state: ExtraState;
  progress?: number; // 0 to 1 while uploading
  yaw_deg?: number | null;
  pitch_deg?: number | null; // qc.json's sign: positive when the nose points up
  code?: string | null; // extra_no_face, extra_duplicate, angle_unknown, or none
  measured?: boolean; // false while QC has no entry for it yet (real mode before #249 C): kept, no chip, no error
}

export type ExtraTone = "ok" | "usable" | "notOk" | "busy";
export interface ExtraStatus { tone: ExtraTone; text: string; unused: boolean }

/**
 * The status line under an extra. Only a missing face is red; a near copy and an unmeasured angle get a dash.
 * A photo with no face or a near copy is not used in the model, so the tile says so.
 */
export function extraStatus(x: Pick<Extra, "state" | "progress" | "yaw_deg" | "pitch_deg" | "code" | "measured">): ExtraStatus {
  if (x.state === "uploading") return { tone: "busy", text: `${t.uploading} %${Math.round((x.progress ?? 0) * 100)}`, unused: false };
  if (x.state === "checking") return { tone: "busy", text: t.extras.measuring, unused: false };
  if (x.code === "extra_no_face") return { tone: "notOk", text: t.extras.noFace, unused: true };
  if (x.code === "extra_duplicate") return { tone: "usable", text: t.extras.duplicate, unused: true };
  if (x.measured === false && !x.code) return { tone: "ok", text: "", unused: false }; // no QC entry: kept, no chip
  if (x.code === "angle_unknown" || x.yaw_deg === null || x.yaw_deg === undefined) return { tone: "usable", text: t.extras.noAngle, unused: false };
  return { tone: "ok", text: angleChip(x.yaw_deg, x.pitch_deg), unused: false };
}

export type ExtraQc = { code: string | null; yaw_deg: number | null; pitch_deg: number | null; measured: boolean };
/** What qc.json says about extra number `i`: its warning code if any (no face first), and its measured yaw and pitch. */
export function extraFromQc(qc: QcReport | null, i: number): ExtraQc {
  const mine = (qc?.warnings ?? []).filter((w) => w.view === "extra" && w.extra_index === i).map((w) => w.code);
  const code = mine.includes("extra_no_face") ? "extra_no_face" : mine.includes("extra_duplicate") ? "extra_duplicate" : (mine[0] ?? null);
  const photo = qc?.photos.find((p) => p.view === "extra" && p.extra_index === i);
  const num = (v: unknown) => (photo?.face_found && typeof v === "number" ? v : null);
  return { code, yaw_deg: num(photo?.yaw_deg), pitch_deg: num(photo?.pitch_deg), measured: Boolean(photo) || mine.length > 0 };
}

/** The measured-angle chip on a filled photo slot (#254): QC's yaw and pitch for that view, or null when none. */
export function slotAngle(qc: QcReport | null, view: string): string | null {
  const p = qc?.photos.find((x) => x.view === view);
  return view !== "video" && p?.face_found && typeof p.yaw_deg === "number" ? angleChip(p.yaw_deg, p.pitch_deg) : null;
}

/** QC for the extra with this server id: its place in the answer's `extras`, then qc.json. Null when it is not there. */
export function extraQc(capture: Capture, id: string): ExtraQc | null {
  const i = (capture.extras ?? []).findIndex((e) => e.id === id);
  return i < 0 ? null : extraFromQc(capture.qc, i);
}

/** The id of the extra an add created: the last one in the answer that no tile holds yet (uploads run one at a time). */
export function newExtraId(capture: Capture, held: readonly (string | undefined)[]): string | null {
  const mine = new Set(held);
  return [...(capture.extras ?? [])].reverse().find((e) => !mine.has(e.id))?.id ?? null;
}

/** The tiles after a server answer: those with an id take QC by id, those the server no longer has go; the rest wait. */
export function applyCapture(list: readonly Extra[], capture: Capture): Extra[] {
  return list.flatMap((x) => {
    if (!x.id) return [x];
    const qc = extraQc(capture, x.id);
    return qc ? [{ ...x, state: "done" as const, progress: undefined, ...qc }] : [];
  });
}

/** The seam for the API (docs/API.md, #265): one photo per call, each answering with the whole capture. */
export interface ExtrasApi {
  add: (file: File, onProgress?: (done: number) => void) => Promise<Capture>; // POST /api/v1/captures/{id}/extras
  remove: (id: string) => Promise<Capture>; // DELETE /api/v1/captures/{id}/extras/{extra_id}
}
let wired: ExtrasApi | null = null;
export const setExtrasApi = (fn: ExtrasApi) => { wired = fn; };
/** The API once wired, else null: the "Ek fotoğraflar" area shows only then, so no one adds photos that go nowhere. */
export const extrasApi = () => wired;
