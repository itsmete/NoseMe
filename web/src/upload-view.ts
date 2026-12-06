// Pieces of the upload screen from MC's draft (web/design/drafts/upload.html, #139): the pose sign, the status
// shapes, each slot's state and the line in the action bar. Kept apart from upload.ts so they can be tested alone.
import type { PhotoSlot } from "./analysis/pose";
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
 * The loading silhouette (design #352): the CC0 demo head's own outline at the nearest traced angle, in the same
 * 360 x 440 box as its still, so the picture lands on it. Traced from the drafts' renders (CC0-derived vectors).
 * Nose to +x when yaw > 0; null (the video) is the front. As drafts/upload.html pose(): a dome rounds the skull and the
 * neck fades through the page's one #sil-mask (silDefs).
 */
export const SIL = new Map<number, string>([
  [0, "M231 0L250 12L272 38L292 76L293 86L295 92L292 130L288 140L285 144L292 146L295 150L297 156L297 166L293 178L293 188L290 198L290 204L285 216L270 220L269 222L267 236L262 256L255 274L256 304L260 312L266 320L278 332L293 342L314 352L359 368L360 370L360 402L0 402L0 370L1 368L46 352L67 342L82 332L94 320L100 312L104 304L105 274L98 256L93 236L91 222L90 220L75 216L70 204L70 198L67 186L67 178L63 166L63 154L70 144L64 138L60 126L57 110L56 88L58 70L67 54L78 40L86 32L91 24L115 0Z"],
  [25, "M236 0L258 18L261 24L273 38L279 48L287 56L291 66L293 82L284 106L289 132L289 144L286 152L286 160L284 170L286 180L286 196L281 210L273 242L273 246L270 254L269 262L262 284L253 302L239 318L231 322L233 326L239 332L247 338L258 344L328 368L358 382L360 384L360 402L0 402L0 364L1 362L24 354L39 346L58 330L73 310L78 298L84 278L85 252L82 236L76 232L71 224L69 218L63 212L54 194L50 182L47 166L49 156L45 146L43 136L43 118L44 108L46 102L46 92L54 60L65 36L77 26L89 12L105 0Z"],
  [-25, "M240 0L247 4L265 10L281 22L303 52L310 70L311 80L315 88L316 98L308 140L308 152L311 156L313 166L307 192L297 212L285 224L277 240L275 252L276 278L285 306L292 318L302 330L321 346L336 354L359 362L360 364L360 402L0 402L0 384L2 382L32 368L102 344L119 334L127 326L129 322L121 318L107 302L98 284L91 262L90 254L84 232L84 228L74 196L74 180L76 170L74 160L74 152L71 144L71 130L73 120L68 106L67 98L64 92L62 80L62 76L65 68L67 50L81 36L84 30L89 24L112 0Z"],
  [45, "M237 0L246 6L267 26L278 34L284 40L300 66L304 78L304 82L296 100L291 104L297 124L297 132L299 138L294 146L295 154L294 156L289 158L291 162L288 166L288 176L290 186L290 200L289 202L291 212L286 220L282 258L280 262L277 276L272 288L271 302L268 308L261 316L257 318L244 322L215 328L213 332L213 342L215 344L229 350L276 364L328 390L332 396L316 398L314 402L0 402L0 366L25 350L35 342L51 324L56 316L66 294L72 276L74 262L73 242L70 238L63 234L53 224L49 212L43 184L34 164L28 130L31 90L42 56L48 48L55 34L76 12L100 0Z"],
  [-45, "M256 0L278 6L295 20L301 26L304 32L316 42L316 44L327 66L329 74L330 94L327 116L327 144L326 154L323 164L321 188L318 194L317 200L315 202L295 244L291 248L286 250L286 262L288 276L294 294L297 302L309 324L325 342L335 350L360 366L360 402L46 402L44 398L28 396L30 392L35 388L80 366L90 362L107 358L137 348L147 342L147 332L145 328L139 326L124 324L103 318L99 316L92 308L89 302L88 288L83 276L77 252L74 220L69 212L71 202L70 200L70 186L72 176L72 166L69 162L71 158L66 156L65 154L66 146L62 140L63 124L69 102L68 96L61 86L62 54L66 46L76 36L87 28L97 16L113 6L119 0Z"],
  [65, "M237 0L251 10L268 18L280 30L289 36L307 62L313 76L313 80L305 98L301 102L294 104L296 108L299 124L299 138L291 146L295 150L295 152L287 160L291 162L291 164L288 166L288 168L306 192L313 206L313 212L307 220L298 224L295 228L295 232L300 244L298 248L290 254L293 260L293 264L292 268L288 272L285 280L286 298L282 306L270 316L245 322L215 326L208 334L205 358L225 366L251 384L251 386L254 390L253 402L0 402L0 374L1 372L18 360L34 344L41 332L54 304L60 268L60 254L61 252L55 244L54 240L48 234L46 228L41 220L37 202L32 192L26 174L20 162L15 126L15 112L16 110L15 92L18 80L30 60L42 32L48 24L68 4L79 0Z"],
  [-65, "M278 0L294 12L299 18L307 24L315 32L324 44L325 50L332 66L333 72L340 92L341 102L340 148L336 160L334 178L332 182L331 190L322 220L318 238L310 250L299 252L300 254L300 268L306 304L320 334L326 344L342 360L359 372L360 374L360 402L107 402L106 390L109 386L109 384L135 366L155 358L152 334L145 326L114 322L90 316L86 314L78 306L75 300L74 296L75 280L73 274L68 268L67 264L69 254L62 248L60 242L65 232L65 228L64 226L53 220L47 212L47 206L54 192L72 168L72 166L69 164L69 162L73 160L65 152L65 150L69 146L61 138L62 134L61 132L62 116L67 98L56 96L50 76L59 58L71 40L84 24L93 16L119 4L123 0Z"],
  [90, "M237 0L242 4L252 8L270 18L288 38L313 74L309 82L307 90L304 94L293 102L296 114L296 132L295 142L292 144L290 148L289 156L295 170L308 186L317 200L319 206L319 212L316 216L302 224L300 228L301 234L305 242L301 248L294 252L297 256L298 262L297 266L291 270L289 274L291 284L291 294L287 302L279 310L269 314L248 320L214 326L205 340L205 358L194 380L186 402L5 402L10 390L32 366L38 352L45 330L49 310L52 282L52 256L43 254L39 246L31 216L25 202L23 192L16 172L9 146L8 140L8 110L10 104L12 80L16 68L24 54L30 38L38 22L55 6L64 0Z"],
  [-90, "M289 0L303 6L309 10L323 22L332 34L340 52L343 70L347 82L352 106L351 134L346 166L341 186L330 218L328 228L328 236L319 254L308 256L308 282L311 310L315 330L325 360L328 366L350 390L355 402L174 402L172 394L169 390L165 378L156 360L155 340L146 326L112 320L91 314L81 310L73 302L69 292L69 284L71 274L69 270L63 266L62 262L63 254L65 252L59 248L55 242L59 234L60 228L58 224L44 216L42 214L41 210L41 206L44 198L65 170L71 156L70 148L68 144L65 142L65 132L64 130L64 114L67 102L60 98L54 92L54 90L46 74L51 64L69 38L75 34L87 22L107 12L122 0Z"],
]);
/** The traced angle nearest to `yaw` (0, ±25, ±45, ±65, ±90). */
export const silYaw = (yaw: number | null) => [...SIL.keys()].reduce((b, k) => (Math.abs(k - (yaw ?? 0)) < Math.abs(b - (yaw ?? 0)) ? k : b));
/** The dome over a traced head (drafts/upload.html dome(), MC 6 Dec: the tracings were cut flat at the top): an ellipse
 *  as wide as the skull at its widest in the top 110 px, centred there and reaching 22 px above the cut. */
export function dome(yaw: number): string {
  const pts = [...SIL.get(yaw)!.matchAll(/(\d+) (\d+)/g)].map((m) => [+m[1]!, +m[2]!] as const);
  let best = { w: 0, a: 0, b: 0, h: 0 };
  for (let h = 4; h <= 110; h += 2) {
    const xs: number[] = [];
    for (let i = 0; i < pts.length; i++) {
      const [x1, y1] = pts[i]!, [x2, y2] = pts[(i + 1) % pts.length]!;
      if ((y1 - h) * (y2 - h) <= 0 && y1 !== y2) xs.push(x1 + ((x2 - x1) * (h - y1)) / (y2 - y1));
    }
    const a = Math.min(...xs), b = Math.max(...xs);
    if (b - a > best.w) best = { w: b - a, a, b, h };
  }
  return `<ellipse cx="${(best.a + best.b) / 2}" cy="${best.h}" rx="${((best.w / 2) * 0.97).toFixed(1)}" ry="${best.h + 22}"/>`;
}

export function silhouetteMarkup(yaw: number | null): string {
  const y = silYaw(yaw);
  return `<g mask="url(#sil-mask)"><path d="${SIL.get(y)}"/>${dome(y)}</g>`;
}

/** The neck fade, once for the page (drafts/upload.html): every silhouette's mask points here. */
export function silDefs(): void {
  if (document.getElementById("sil-mask")) return;
  const el = svg("0 0 0 0", `<defs><linearGradient id="sil-fade" gradientUnits="userSpaceOnUse" x1="0" y1="308" x2="0" y2="414"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient><mask id="sil-mask" maskUnits="userSpaceOnUse" x="0" y="-40" width="360" height="480"><rect y="-40" width="360" height="480" fill="url(#sil-fade)"/></mask></defs>`);
  el.setAttribute("width", "0");
  el.setAttribute("height", "0");
  el.setAttribute("style", "position:absolute");
  document.body.append(el);
}

/** The silhouette breathes while something loads; `still` when nothing will (a filled slot's photo that cannot be shown). */
export const silhouetteClass = (still: boolean) => (still ? "sil still" : "sil");

export function poseSilhouette(yaw: number | null, still = false): SVGElement {
  silDefs();
  const el = svg("0 -40 360 480", silhouetteMarkup(yaw));
  el.setAttribute("class", silhouetteClass(still));
  el.setAttribute("preserveAspectRatio", "xMidYMid meet");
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
    if (slot !== "extra") taken.add(slot); // any number of extras (#367), one photo per slot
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

/** Why a dropped photo can still be an extra: no slot took it, or MediaPipe lost the face at a steep angle
 *  (drafts/upload.html DROP, row 25). A photo with no face is often exactly the useful one for the model
 *  (a profile past 80°, a shot from below), so it is offered too, with the angle left unknown (MC, bus #1180). */
export const EXTRA_REASONS = ["unsure", "taken", "sharper", "noFace"] as const;

/** The placement rows: the photos with a slot, then, when extras are on, every remaining photo that is a real,
 *  readable picture (even with no face found), as an extra (#367). The rest (duplicate, not a photo, unreadable)
 *  stay under "Yerleştirilemedi". */
export function placeRows<S extends string>(plan: { placed: { slot: S; index: number }[]; unplaced: { index: number; reason: string }[] }, extrasOn: boolean) {
  const asExtra = extrasOn ? plan.unplaced.filter((u) => (EXTRA_REASONS as readonly string[]).includes(u.reason)) : [];
  return {
    rows: [...plan.placed.map((p) => ({ slot: p.slot as S | "extra", index: p.index })), ...asExtra.map((u) => ({ slot: "extra" as S | "extra", index: u.index }))],
    skipped: plan.unplaced.filter((u) => !asExtra.includes(u)),
  };
}

/** The busy line: "Yükleniyor %62" while a file goes up with a known share, else the busy word as it is (#367). */
export const busyLabel = (busy: string, progress: number | undefined) =>
  busy === t.uploading && progress !== undefined ? `${t.uploading} %${Math.round(Math.min(1, Math.max(0, progress)) * 100)}` : busy;

/** An extra on its way up: "uploading" with its share, then "checking" (Açı ölçülüyor) once all of it is sent. */
export const extraUpState = (done: number): { state: "uploading" | "checking"; progress?: number } =>
  done >= 1 ? { state: "checking" } : { state: "uploading", progress: done };

/** Step by step (drafts/upload.html): a required photo counts as in once QC finds it usable; one it refuses keeps its step open. */
export const stepDone = (look: SlotLook) => look === "ok" || look === "usable";

/** The steps of the step by step view: the three required photos, then the two profiles, asked for plainly but optional
 *  (MC, 6 Dec; DECISIONS 35). */
export const STEPS: readonly PhotoSlot[] = ["front", "right45", "left45", "right90", "left90"];
export interface StepState { done: boolean; required: boolean; skipped: boolean }

/** Which profile (90°) is still empty, skipped or not: the ready card names it and says what that costs (DECISIONS 35,
 *  hub and main-rev1 on #470). `steps` follow STEPS; null once both are in. */
export function profileMissing(steps: readonly StepState[]): "both" | "right90" | "left90" | null {
  const out = STEPS.filter((_, i) => !steps[i]?.required && !steps[i]?.done) as ("right90" | "left90")[];
  return out.length > 1 ? "both" : out[0] ?? null;
}

/** Where the steps go next: the first required photo missing, else the first profile neither in nor skipped, else the
 *  ready card (one past the last step). */
export function nextStep(steps: readonly StepState[]): number {
  const i = steps.findIndex((s) => s.required && !s.done);
  if (i >= 0) return i;
  const j = steps.findIndex((s) => !s.required && !s.done && !s.skipped);
  return j < 0 ? steps.length : j;
}

/**
 * The step shown: the one pinned (picked by the person, or held a moment after its photo came in), else `nextStep`.
 * The ready card only once every required photo is in.
 */
export function guideStep(steps: readonly StepState[], pinned: number | null): number {
  const n = steps.length, at = pinned ?? nextStep(steps);
  return at >= n && steps.every((s) => s.done || !s.required) ? n : Math.min(at, n - 1);
}

/**
 * The step card's buttons: Sonraki and Değiştir once its photo is in (unless it is being redone), else the ways to add one.
 * When the video already in can give this pose a frame (the tile's "Videodan kare seç" rule), Videodan al and Kare seç
 * are one joined control.
 */
export function stepActions(done: boolean, redo: boolean, frame: boolean): "next" | "add" | "addPair" {
  if (done && !redo) return "next";
  return frame ? "addPair" : "add";
}

/** The photo limits under the help's tips, in one line: "Fotoğraf: JPEG, PNG, HEIC · Maks 20 MB". */
export function helpLimits(l: Limits): string {
  const photo = limitChips(l)[0]!;
  const kinds = photo.chips.filter((c) => !c.soft).map((c) => c.text).join(", ");
  return [`${photo.title}: ${kinds}`, ...photo.chips.filter((c) => c.soft).map((c) => c.text)].join(" · ");
}
