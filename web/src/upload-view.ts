// Pieces of the upload screen from MC's draft (web/design/drafts/upload.html, #139): the pose sign, the status
// shapes, each slot's state and the line in the action bar. Kept apart from upload.ts so they can be tested alone.
import { hasError, warningsFor } from "./qc";
import { t } from "./strings";
import type { Capture, Input, Slot } from "./types";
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
export function slotStatus(st: { lost?: boolean; search?: unknown; noFrame?: unknown }, look: SlotLook)
  : Exclude<SlotLook, "empty"> | "lost" | "search" | "noFrame" | null {
  if (st.lost) return "lost";
  if (st.search) return "search";
  if (st.noFrame) return "noFrame";
  return look === "empty" ? null : look;
}

/** Whether a frame search used up this video for the slot: only an end with nothing found (MC, #150); a cancel does not. */
export const searchSpent = (end: { noFrame?: unknown }) => !!end.noFrame;

/** Which buttons a slot offers: a retry or an ask wins, Vazgeç while searching, none while busy or picking, else by fill. */
export function slotActionKinds(st: { retry?: unknown; ask?: unknown; search?: unknown; busy?: string; frames?: unknown }, filled: boolean) {
  if (st.retry) return "retry";
  if (st.ask) return "ask";
  if (st.search) return "search";
  if (st.busy || st.frames) return "none";
  return filled ? "filled" : "empty";
}

/** The line above "Modeli oluştur": what is missing, what to fix, or that it is ready. */
export function barText(capture: Capture | null): string {
  const missing = REQUIRED_SLOTS.filter((s) => !capture?.inputs[s]).length;
  if (missing) return t.missing(missing);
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

const ICONS = {
  ok: '<path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  running: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/>',
  warning: '<path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
  failed: '<path d="M8 1.8l6.2 6.2L8 14.2 1.8 8z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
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
