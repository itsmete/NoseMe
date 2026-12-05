// Pieces of the upload screen from MC's draft (web/design/drafts/upload.html, #139): the pose sign, the status
// shapes, each slot's state and the line in the action bar. Kept apart from upload.ts so they can be tested alone.
import { hasError, warningsFor } from "./qc";
import { t } from "./strings";
import type { Capture, Input, Limits, Slot } from "./types";
import { REQUIRED_SLOTS, SLOTS } from "./types";

/** A slot's look: empty, at work, or filled and judged by QC. Status is a shape (components.css). */
export type SlotLook = "empty" | "busy" | "ok" | "usable" | "notOk";

export function slotLook(capture: Capture | null, slot: Slot, busy: boolean): SlotLook {
  if (busy) return "busy";
  if (!capture?.inputs[slot]) return "empty";
  if (hasError(capture.qc, slot)) return "notOk";
  return warningsFor(capture.qc, slot).some((w) => w.severity === "warning") ? "usable" : "ok";
}

/** The chip beside a slot's name: a lost connection, a frame search or its empty end, the work under way, QC's judgement. */
export function slotStatus(st: { lost?: boolean; search?: unknown; noFrame?: unknown; failed?: unknown; ask?: unknown }, look: SlotLook)
  : Exclude<SlotLook, "empty"> | "lost" | "search" | "noFrame" | "failed" | "ask" | null {
  if (st.lost) return "lost";
  if (st.search) return "search";
  if (st.noFrame) return "noFrame";
  if (st.failed) return "failed"; // the browser could not shrink or clip it: "Yüklenmedi", nothing was sent
  if (st.ask) return "ask"; // too large or too long: "Çok büyük" or "Çok uzun" until the person picks from "Yönet"
  return look === "empty" ? null : look;
}

/** A tile's picture and text as keys. A key that differs from the last render eases that part in (design #319);
 *  the busy text is left out, so upload progress redraws never replay the motion. */
export function tileKeys(preview: string | undefined, chip: ReturnType<typeof slotStatus>,
  st: { error?: string; failed?: string; noFrame?: unknown }): { pic: string; meta: string } {
  return { pic: preview ?? "", meta: [chip ?? "", st.error ?? "", st.failed ?? "", st.noFrame ?? ""].join("|") };
}

/** Which parts of a tile ease in: none on the first render, else the ones whose key changed. */
export function tileEnter(last: { pic: string; meta: string } | undefined, now: { pic: string; meta: string }): string[] {
  if (!last) return [];
  return [...(last.pic !== now.pic ? ["enter-pic"] : []), ...(last.meta !== now.meta ? ["enter-meta"] : [])];
}

/** Whether a frame search used up this video for the slot: only an end with nothing found (MC, #150); a cancel does not. */
export const searchSpent = (end: { noFrame?: unknown }) => !!end.noFrame;

/** Which buttons a slot offers: a retry or an ask wins, Vazgeç while searching, none while busy or picking, else by fill. */
export function slotActionKinds(st: { retry?: unknown; failed?: unknown; ask?: unknown; search?: unknown; busy?: string; frames?: unknown }, filled: boolean) {
  if (st.retry) return "retry";
  if (st.failed) return "failed";
  if (st.ask) return "ask";
  if (st.search) return "search";
  if (st.busy || st.frames) return "none";
  return filled ? "filled" : "empty";
}

/** The line above "Modeli oluştur": what is missing, what to fix, or that it is ready. */
export function barText(capture: Capture | null): string {
  const missing = REQUIRED_SLOTS.filter((s) => !capture?.inputs[s]).length;
  if (missing) return t.missing(REQUIRED_SLOTS.length - missing, REQUIRED_SLOTS.length);
  return SLOTS.some((s) => hasError(capture!.qc, s)) ? t.fix : t.ready;
}

/** Megabytes with a decimal comma, at most one decimal, as in the draft. */
export const mb = (bytes: number) => (bytes / 1024 / 1024).toLocaleString("tr-TR", { maximumFractionDigits: 1 });

/** A size people can read: kilobytes under 1 MB, where megabytes would round to "0 MB", else as `mb`. */
export const fileSize = (bytes: number) =>
  bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${mb(bytes)} MB`;

/** "JPEG · 2,4 MB" (or "JPEG · 40 KB") under a filled slot. */
export function fileMeta(input: Input): string {
  const type = (input.type.split("/")[1] ?? input.type).toUpperCase().replace("QUICKTIME", "MOV");
  return `${type} · ${fileSize(input.bytes)}`;
}

const NS = "http://www.w3.org/2000/svg";
function svg(viewBox: string, markup: string): SVGElement {
  const el = document.createElementNS(NS, "svg");
  el.setAttribute("viewBox", viewBox);
  el.setAttribute("aria-hidden", "true");
  el.innerHTML = markup; // fixed markup built in this file from numbers, never data
  return el;
}

// Status shapes (MC's notes on #183): check fits, dash usable, cross does not fit, up arrow uploading, half disc at
// work, triangle for a file that needs a choice or a lost connection.
const line = (d: string) => `<path d="${d}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
const ICONS = {
  ok: line("M3 8.5l3 3 7-7"),
  usable: line("M3.5 8h9"),
  notOk: line("M4 4l8 8M12 4l-8 8"),
  up: `<g class="up">${line("M8 13.5V3M3.8 7.2L8 3l4.2 4.2")}</g>`,
  running: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/>',
  warning: '<path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
};
export const statusIcon = (kind: keyof typeof ICONS) => svg("0 0 16 16", ICONS[kind]);

/**
 * The pose sign of the draft: a head seen from the camera, turned by `yaw` (positive shows the person's right
 * cheek, the nose to the viewer's right). Null draws the video sign, a head with an arrow turning over it.
 */
export function poseGlyph(yaw: number | null): SVGElement {
  const R = 60, rx = 49, P = (d: number) => (d * Math.PI) / 180;
  const lon = (d: number) => Math.sin(P(d)), vis = (d: number) => Math.cos(P(d));
  let s = `<ellipse class="pose-line" cx="0" cy="0" rx="${rx}" ry="${R}"/>`;
  if (yaw === null) {
    s += `<path class="pose-soft" d="M0 ${-R} A${rx * 0.5} ${R} 0 0 1 0 ${R}"/>`;
    s += `<path class="pose-turn" d="M${-rx - 6} -${R + 8} A${rx + 10} 22 0 0 0 ${rx + 6} -${R + 8}"/>`;
    s += `<path class="pose-turn" d="M${rx - 2} -${R + 15} L${rx + 6} -${R + 8} L${rx - 4} -${R + 2}"/>`;
    return svg("-80 -80 160 160", s);
  }
  const m = rx * Math.sin(P(yaw));
  if (Math.abs(yaw) < 89) s += `<path class="pose-soft" d="M0 ${-R} A${Math.abs(m) || 0.01} ${R} 0 0 ${yaw >= 0 ? 1 : 0} 0 ${R}"/>`;
  s += `<path class="pose-soft" d="M${-rx} -6 L${rx} -6"/>`;
  for (const e of [-32, 32]) { // eyes
    const l = yaw + e;
    if (vis(l) < 0.15) continue;
    const x = rx * lon(l), w = 8 * vis(l);
    s += `<path class="pose-line" d="M${x - w} -10 Q${x} -15 ${x + w} -10"/>`;
  }
  const nx = rx * lon(yaw), out = 16 * Math.sin(P(yaw)); // the nose points where the face points
  s += `<path class="pose-line" d="M${nx * 0.92} -2 L${nx + out} 22 L${nx * 0.9 + out * 0.2} 26"/>`;
  const mw = 13 * vis(yaw);
  if (vis(yaw) > 0.1) s += `<path class="pose-line" d="M${nx * 0.95 - mw} 38 Q${nx * 0.95} 41 ${nx * 0.95 + mw} 38"/>`;
  for (const e of [-90, 90]) { // ears
    const l = yaw + e;
    if (vis(l) < 0.05) continue;
    const x = rx * lon(l) * 0.98;
    s += `<path class="pose-line" d="M${x} -12 q${-8 * Math.sign(x) * vis(l)} 12 0 24"/>`;
  }
  return svg("-80 -80 160 160", s);
}

/**
 * The loading silhouette of #242: a plain head-and-shoulders shape for the angle, shown (breathing, in CSS) until the
 * demo head's still replaces it. Nose to +x when yaw > 0, as in the stills; null (the video) is the front.
 */
export function silhouetteMarkup(yaw: number | null): string {
  const k = yaw === null ? 0 : Math.sin((yaw * Math.PI) / 180), side = Math.sign(k) || 1, a = Math.abs(k);
  const hx = -side * 6 * a; // the skull's centre drifts back as it turns
  const ear = a > 0.98 ? "" : `<ellipse cx="${(-side * 40 * a).toFixed(1)}" cy="-8" rx="${(6 + 2 * a).toFixed(1)}" ry="12"/>`
    + (a < 0.5 ? `<ellipse cx="${(side * 40 * (1 - a)).toFixed(1)}" cy="-8" rx="6" ry="12"/>` : "");
  const nx = side * (40 * a + 2);
  const nose = a < 0.2 ? "" : `<path d="M${(nx - side * 6).toFixed(1)} -16 L${(nx + side * 9 * a).toFixed(1)} 12 L${(nx - side * 4).toFixed(1)} 20 Z"/>`;
  const chin = a < 0.2 ? "" : `<ellipse cx="${(side * 24 * a).toFixed(1)}" cy="28" rx="11" ry="9"/>`;
  return `<path d="M-20 26 C-20 50 -26 62 -62 72 L-66 80 L66 80 L62 72 C26 62 20 50 20 26 Z" transform="translate(${(-side * 8 * a).toFixed(1)} 0)"/>`
    + `<ellipse cx="${hx.toFixed(1)}" cy="-12" rx="${(40 + 6 * a).toFixed(1)}" ry="50"/>${ear}${nose}${chin}`;
}

/** The silhouette breathes while something loads; `still` when nothing will (a filled slot's photo that cannot be shown). */
export const silhouetteClass = (still: boolean) => (still ? "sil still" : "sil");

export function poseSilhouette(yaw: number | null, still = false): SVGElement {
  const el = svg("-80 -80 160 160", silhouetteMarkup(yaw));
  el.setAttribute("class", silhouetteClass(still));
  return el;
}

/** The busy shape: the up arrow while the file goes up, the half disc for any other work (checking, shrinking). */
export const busyIcon = (busy: string): keyof typeof ICONS => (busy === t.uploading ? "up" : "running");

/** A file over the limits, as the tile and its "Yönet" menu describe it. `seconds` 0: the length is unknown. */
export type TooBig = { kind: "photo"; bytes: number; maxBytes: number }
  | { kind: "video"; compress: boolean; bytes: number; maxBytes: number; seconds: number; maxSec: number };

/** The tile's status word and short line, the menu's head line, the fix with its note, and "choose another". */
export function tooBigView(x: TooBig) {
  const maxMb = Math.round(x.maxBytes / 1024 / 1024);
  const size = { label: t.tooLargeLabel, short: t.tooLargeShort(mb(x.bytes), maxMb) };
  if (x.kind === "photo")
    return { ...size, head: t.tooBigPhoto(mb(x.bytes)), action: t.compress, note: t.shrinkNote(maxMb), other: t.chooseOther };
  const video = { action: x.compress ? t.compressVideo : t.clip, note: x.compress ? t.compressNote : t.clipNote(x.maxSec), other: t.chooseOtherVideo };
  if (x.compress) return { ...size, ...video, head: t.bigVideo(mb(x.bytes)) };
  const sec = Math.round(x.seconds);
  if (sec <= 0) return { ...size, ...video, head: t.tooBigVideo(0, fileSize(x.bytes), x.maxSec, maxMb) };
  return { label: t.tooLongLabel, short: t.tooLongShort(sec, x.maxSec), ...video, head: t.tooLongVideo(sec, x.maxSec) };
}

/** The limits as chips from GET /api/v1/limits: the types the picker takes, then the caps (`soft`). */
export function limitChips(l: Limits): { title: string; chips: { text: string; soft: boolean }[] }[] {
  const type = (m: string) => ({ text: (m.split("/")[1] ?? m).toUpperCase().replace("QUICKTIME", "MOV"), soft: false });
  const cap = (text: string) => ({ text, soft: true });
  return [
    { title: t.limitPhoto, chips: [...l.photo.types.map(type), cap(t.maxSize(Math.round(l.photo.max_bytes / 1024 / 1024)))] },
    { title: t.limitVideo, chips: [...l.video.types.map(type), cap(t.maxSize(Math.round(l.video.max_bytes / 1024 / 1024))), cap(t.maxLen(l.video.max_seconds))] },
  ];
}

/** The menu item that ArrowDown or ArrowUp moves to from item `i` of `n`, round the ends; other keys stay. */
export function menuStep(i: number, n: number, key: string): number {
  if (key === "ArrowDown") return (i + 1) % n;
  if (key === "ArrowUp") return (i - 1 + n) % n;
  return i;
}

// One line icon per tip, in the order of t.tips: light, neutral face, no glasses, fill the frame, phone at eye level.
const TIPS = [
  '<circle cx="9" cy="9" r="3.2"/><path d="M9 1.8v1.8M9 14.4v1.8M1.8 9h1.8M14.4 9h1.8M3.9 3.9l1.3 1.3M12.8 12.8l1.3 1.3M3.9 14.1l1.3-1.3M12.8 5.2l1.3-1.3"/>',
  '<circle cx="9" cy="9" r="7"/><path d="M6.4 7.2v.4M11.6 7.2v.4M6.2 11.6h5.6"/>',
  '<circle cx="5.2" cy="10" r="2.7"/><circle cx="12.8" cy="10" r="2.7"/><path d="M7.9 10h2.2M2.5 2.5l13 13"/>',
  '<path d="M2 6V2.5h3.5M12.5 2.5H16V6M16 12v3.5h-3.5M5.5 15.5H2V12"/><ellipse cx="9" cy="9" rx="3.6" ry="4.6"/>',
  '<rect x="5.5" y="2" width="7" height="14" rx="1.8"/><path d="M1.5 7h2.5M14 7h2.5" stroke-dasharray="1.4 1.6"/>',
];
export const tipIcon = (i: number) => svg("0 0 18 18", TIPS[i] ?? TIPS[0]!);

/** What the browser is doing to a file before it goes up (#199): shrinking a photo, or compressing or clipping a video. */
export type Work = { mode: "shrink" | "compress" | "clip"; done: number; total: number };

/** The status word for the work, and for a video the line under its bar: "6 / 15 sn · Bu sekmeyi açık tutun." */
export function workView(w: Work): { label: string; line: string | null; share: number } {
  return { label: t.work[w.mode], line: w.total ? t.workProgress(Math.floor(w.done), w.total) : null, share: w.total ? Math.min(1, w.done / w.total) : 0 };
}

/** The line in the several-photos strip (#196): reading first, then the call to drop while files are dragged over. */
export const stripText = (reading: boolean, dragging: boolean) => (reading ? t.dropReading : dragging ? t.dropHere : t.dropTitle);

/** What "Kaldır" deletes: the photo on the server when the slot has one, else only the tile's state. */
export const removeKind = (hasInput: boolean): "server" | "local" => (hasInput ? "server" : "local");

/**
 * The photos a placement uploads: each placed row's kept slot. "Yüklenmesin" (null) drops the row, a slot chosen twice
 * goes to the first row, and a slot that is no longer `open` (filled meanwhile) takes none.
 */
export function finalPlacement<S extends string>(placed: { slot: S; index: number }[], choice: (S | null)[],
  open: (slot: S) => boolean = () => true): { slot: S; index: number }[] {
  const taken = new Set<S>();
  return placed.flatMap((p, k) => {
    const slot = choice[k] === undefined ? p.slot : choice[k];
    if (!slot || taken.has(slot) || !open(slot)) return [];
    taken.add(slot);
    return [{ slot, index: p.index }];
  });
}

/** The video tile's frames of the demo head, right to left (#183 draft's TURN). */
export const TURN = [60, 45, 30, 15, 0, -15, -30, -45, -60];

/** The next video frame and direction: it runs to one end, turns, runs back. */
export function turnNext(f: number, dir: 1 | -1, n = TURN.length): [number, 1 | -1] {
  const d: 1 | -1 = f + dir < 0 || f + dir > n - 1 ? (-dir as 1 | -1) : dir;
  return [f + d, d];
}

/** The tips example shows front, right, left in turn, as the three photos are taken. */
export const EXAMPLE = [0, 45, -45];
