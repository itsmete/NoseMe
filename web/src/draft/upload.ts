// The upload screen: web/design/drafts/upload.html, MC's approved draft, in the app ("kodu alıp FE ile birleştireceksin
// ... tek bit HTML kodu değiştirmeyeceksin"). BODY is the draft's <body> markup as written there; page() is its module
// script, line for line, with its templates, state machine, rendering and event wiring unchanged. The app's parts: the
// capture and the API calls (api.ts through main.ts's context, instead of live.js), one upload at a time and one capture
// per run; the photo check (analysis/, instead of vision.js); HEIC previews (heic.ts); shrinking, clipping and video
// length (media.ts); the camera request (webcam.ts); the shutter sound (shutter.ts); "Modeli oluştur" (start.ts) and
// the screens it leads to (main.ts). The draft's mock paths (no API) and its review switches (?flow, ?menu, ?took,
// ?head, ?cam) are left out: the app is always live.
// @ts-nocheck: the draft's code as written.
/* eslint-disable */
import { analyzePhoto } from "../analysis/analyze";
import { api } from "../api";
import { DEMO_GLB } from "../demo-head";
import { newExtraId } from "../extras";
import { heicPreview as decodeHeic, isHeic } from "../heic";
import { canClip, clipVideo, compressPhoto, videoFix, videoSeconds as readSeconds } from "../media";
import { playShutter, unlockSound } from "../shutter";
import { startOutcome } from "../start";
import type { Shots } from "../capture";
import type { Capture, Job, Limits } from "../types";
import { extraGoneOutcome } from "../upload";
import { cameraAvailable, requestCamera } from "../webcam";
import { chrome, closeSheet, nav, openDelete } from "./chrome";
import { renderYaws } from "./head3d.js";
import { mountDraft } from "./page";
import S from "./strings.tr.json";

const BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <ol class="steps" id="steps"></ol>
  <button class="link del" id="delete"></button>
</header>

<main class="guide" id="guide" hidden><div class="g-steps-wrap"><ol class="g-steps still" id="g-steps"></ol></div><div class="g-main" id="g-main"></div></main>

<main class="page">
  <section class="intro">
    <h1 class="h1" id="title"></h1>
    <p class="lead" id="lead"></p>
  </section>
  <div>
    <section class="many" id="many"></section>
    <section class="group">
      <p class="kicker" id="k-required"></p>
      <div class="slots" id="required"></div>
    </section>
    <section class="group" id="extras-g">
      <div class="g-head"><p class="kicker" id="k-optional"></p><span class="small muted" id="x-count"></span></div>
      <p class="small muted x-lead" id="x-lead"></p>
      <div class="slots" id="optional"></div>
      <p class="small muted x-hint" id="x-hint"></p>
      <p class="small muted x-video" id="x-video"></p>
    </section>
  </div>
  <aside class="tips">
    <div class="example" aria-hidden="true"><img id="ex-a" alt=""><img id="ex-b" alt=""><span class="level"></span><span class="frame"><i></i><i></i><i></i><i></i></span></div>
    <h2 class="h3" id="tips-title"></h2>
    <ul id="tips"></ul>
    <div class="limits" id="limits"></div>
  </aside>
</main>

<footer class="actionbar">
  <div class="in">
    <div class="state"><span class="h3" id="state-main"></span></div>
    <button class="btn btn-primary" id="start"></button>
  </div>
</footer>`;

export interface UploadCtx {
  limits: Limits;
  readonly capture: Capture | null;
  setCapture(c: Capture | null): void;
  /** "Modeli oluştur" started (or found) a job. */
  startJob(job: Job): void;
  /** The capture went away on the server: forget it and say so. */
  gone(): void;
  /** "Verilerimi sil", after the draft's own sheet asked. */
  wipe(): void;
  /** "Baştan başla", after the draft's own sheet asked. */
  restartAll(): void;
  /** A passed step's link in the top bar. */
  go(href: string): void;
  /** A line for the bar at the bottom (resume.ts). */
  notice?: string;
  /** Shots kept on the phone's capture guide (/cek): uploaded as the screen opens, as if picked here. */
  shots?: Shots;
  /** No connection, or a full queue, while a photo went up: states.html's offline / queueFull screen waits quietly, then
   *  this page opens again and sends `pending` (hub, 6 Dec: the approved states, the app's quiet retry behind them). */
  paused(kind: "offline" | "queueFull", pending: Shots): void;
  /** A full queue when starting the model: the queueFull state, which starts it by itself once there is room. */
  queueFull(): void;
}

export function uploadPage(ctx: UploadCtx): () => void {
  // decided before the first paint, so the tiles never flash before the steps (MC, 6 Dec)
  const m = mountDraft("upload", "guided v-guide");
  const tpl = document.createElement("template");
  tpl.innerHTML = BODY;
  m.add(...tpl.content.childNodes);
  for (const a of document.querySelectorAll<HTMLAnchorElement>('a[href="home.html"]')) a.href = "/";
  const bar = document.querySelector<HTMLElement>(".topbar")!;
  nav(bar, { photos: "/fotograflar" }, ctx.go, ctx.restartAll);
  chrome(bar);
  // Everything the page hangs on the document and the clock goes with it.
  const ac = new AbortController(), life = { on: true, signal: ac.signal, free: [] as (() => void)[] };
  const addHTML = (html: string) => { const t = document.createElement("template"); t.innerHTML = html; m.add(...t.content.childNodes); };
  void page(ctx, life, (el: Node) => m.add(el), addHTML).catch((e) => console.error("upload page", e));
  return () => {
    life.on = false;
    ac.abort();
    life.free.forEach((f) => { try { f(); } catch { /* not started yet */ } });
    document.querySelectorAll(".scrim.pick").forEach((x) => x.remove());
    m.done();
  };
}

async function page(ctx, life, add, addHTML) {
const sig = { signal: life.signal };
addEventListener('pointerdown', unlockSound, { capture: true, once: true, signal: life.signal });   // shutter.js: the first press wakes the audio
// live.js's calls on the app's api.ts. Uploads and removals run one after another, so each answer is the newest capture.
let queue = Promise.resolve(), starting = false;
const serial = fn => { const p = queue.then(fn); queue = p.catch(() => {}); return p; };
const keep = c => { capture = c; ctx.setCapture(c); };
const putInput = (captureId, slot, file, onProgress) => serial(() => api.upload(captureId, slot, file, file.name || slot, onProgress));
// The new extra is the last one in the answer that no tile holds yet (extras.ts).
const postExtra = (captureId, file, onProgress) => serial(async () => { const c = await api.addExtra(captureId, file, file.name || 'extra', onProgress);
  return { capture: c, id: newExtraId(c, [...extras, ...xpending].map(x => x.id)) }; });
// A 404 on an extra can mean only that extra is gone: ask the capture before calling it gone (upload.ts extraGoneOutcome).
const extraGone = async () => { const o = await extraGoneOutcome(capture.id, api); if (o.kind === 'gone') { ctx.gone(); return true; }
  if (o.kind === 'capture') { keep(o.capture); return true; } return false; };
// vision.js's analyze() on the app's own check (analysis/analyze.ts): { faceCount, yaw, slot, sharpness } or null.
const VISION = { async analyze(img) { const a = await analyzePhoto(img); return !a ? null : !a.faceCount ? { faceCount: 0 } : { faceCount: a.faceCount, yaw: a.angles.yaw, slot: a.slot, sharpness: a.sharpness }; } };
const vision = async () => VISION;
life.free.push(() => { if (cam) camClose(); });
const $ = s => document.querySelector(s);
const fill = (t, p) => t.replace(/\{(\w+)\}/g, (_, k) => p[k]);

// GET /api/v1/limits and GET /api/v1/captures/{id} (docs/API.md 3.1, 3.2) plus UI-only slot states.
const LIMITS = ctx.limits;
const extras = [];   // the API's extras, as they come back
const scene = Object.fromEntries(['front', 'right45', 'left45', 'right90', 'left90', 'video'].map(k => [k, { state: 'empty' }]));
let capture = ctx.capture, liveNote = ctx.notice || '';
let videoFile = null, videoSec = 0;   // live: the chosen video, kept in this tab for the frame search (see take)
const local = {}, previews = {};   // per slot: a state the API does not know yet (uploading, too large); this session's pictures
const TYPE = { 'image/jpeg': 'JPEG', 'image/png': 'PNG', 'image/heic': 'HEIC', 'video/mp4': 'MP4', 'video/quicktime': 'MOV' };
const busyAny = () => Object.values(local).some(l => ['uploading', 'checking'].includes(l.state));
// Take a photo: only where the browser sees a camera (MC: capture shows where a camera is).
const HAS_CAM = cameraAvailable() && !!(navigator.mediaDevices?.enumerateDevices && (await navigator.mediaDevices.enumerateDevices().catch(() => [])).some(d => d.kind === 'videoinput'));
// Fotoğraf seç: a folder, its front half open toward us (MC, 6 Dec: a folder, not a file).
const FILE_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.6V3.4h4l1.5 1.6h5.1v2"/><path d="M2 12.6l2.2-5.6h10.2l-2.2 5.6z"/></svg>';
const CAM_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M2 5.5h2.6L6 3.5h4l1.4 2H14v7H2z"/><circle cx="8" cy="9" r="2.3"/></svg>';
const YAW = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90, video: null };
const REQUIRED = ['front', 'right45', 'left45'], OPTIONAL = ['right90', 'left90', 'video'];

// Pose sign: a head seen from the camera, turned by yaw (+ shows the person's right cheek, nose to the right).
let IMG = null;   // rendered demo heads by yaw, once ready
// Until the rendered heads are ready, each tile shows the demo head's own outline at the nearest angle, colourless and
// breathing (MC, 6 Dec: the 3D head's silhouette, not a drawn one). Traced from renderYaws at its default 360 x 440
// framing (alpha over 24, outermost runs per 2 px row, simplified to under 1 px), so the picture lands on it; the
// neck fades as in the pictures (70 to 94 % of the height). Nose to +x when yaw > 0.
const SIL = {
  0: 'M231 0L250 12L272 38L292 76L293 86L295 92L292 130L288 140L285 144L292 146L295 150L297 156L297 166L293 178L293 188L290 198L290 204L285 216L270 220L269 222L267 236L262 256L255 274L256 304L260 312L266 320L278 332L293 342L314 352L359 368L360 370L360 402L0 402L0 370L1 368L46 352L67 342L82 332L94 320L100 312L104 304L105 274L98 256L93 236L91 222L90 220L75 216L70 204L70 198L67 186L67 178L63 166L63 154L70 144L64 138L60 126L57 110L56 88L58 70L67 54L78 40L86 32L91 24L115 0Z',
  25: 'M236 0L258 18L261 24L273 38L279 48L287 56L291 66L293 82L284 106L289 132L289 144L286 152L286 160L284 170L286 180L286 196L281 210L273 242L273 246L270 254L269 262L262 284L253 302L239 318L231 322L233 326L239 332L247 338L258 344L328 368L358 382L360 384L360 402L0 402L0 364L1 362L24 354L39 346L58 330L73 310L78 298L84 278L85 252L82 236L76 232L71 224L69 218L63 212L54 194L50 182L47 166L49 156L45 146L43 136L43 118L44 108L46 102L46 92L54 60L65 36L77 26L89 12L105 0Z',
  '-25': 'M240 0L247 4L265 10L281 22L303 52L310 70L311 80L315 88L316 98L308 140L308 152L311 156L313 166L307 192L297 212L285 224L277 240L275 252L276 278L285 306L292 318L302 330L321 346L336 354L359 362L360 364L360 402L0 402L0 384L2 382L32 368L102 344L119 334L127 326L129 322L121 318L107 302L98 284L91 262L90 254L84 232L84 228L74 196L74 180L76 170L74 160L74 152L71 144L71 130L73 120L68 106L67 98L64 92L62 80L62 76L65 68L67 50L81 36L84 30L89 24L112 0Z',
  45: 'M237 0L246 6L267 26L278 34L284 40L300 66L304 78L304 82L296 100L291 104L297 124L297 132L299 138L294 146L295 154L294 156L289 158L291 162L288 166L288 176L290 186L290 200L289 202L291 212L286 220L282 258L280 262L277 276L272 288L271 302L268 308L261 316L257 318L244 322L215 328L213 332L213 342L215 344L229 350L276 364L328 390L332 396L316 398L314 402L0 402L0 366L25 350L35 342L51 324L56 316L66 294L72 276L74 262L73 242L70 238L63 234L53 224L49 212L43 184L34 164L28 130L31 90L42 56L48 48L55 34L76 12L100 0Z',
  '-45': 'M256 0L278 6L295 20L301 26L304 32L316 42L316 44L327 66L329 74L330 94L327 116L327 144L326 154L323 164L321 188L318 194L317 200L315 202L295 244L291 248L286 250L286 262L288 276L294 294L297 302L309 324L325 342L335 350L360 366L360 402L46 402L44 398L28 396L30 392L35 388L80 366L90 362L107 358L137 348L147 342L147 332L145 328L139 326L124 324L103 318L99 316L92 308L89 302L88 288L83 276L77 252L74 220L69 212L71 202L70 200L70 186L72 176L72 166L69 162L71 158L66 156L65 154L66 146L62 140L63 124L69 102L68 96L61 86L62 54L66 46L76 36L87 28L97 16L113 6L119 0Z',
  65: 'M237 0L251 10L268 18L280 30L289 36L307 62L313 76L313 80L305 98L301 102L294 104L296 108L299 124L299 138L291 146L295 150L295 152L287 160L291 162L291 164L288 166L288 168L306 192L313 206L313 212L307 220L298 224L295 228L295 232L300 244L298 248L290 254L293 260L293 264L292 268L288 272L285 280L286 298L282 306L270 316L245 322L215 326L208 334L205 358L225 366L251 384L251 386L254 390L253 402L0 402L0 374L1 372L18 360L34 344L41 332L54 304L60 268L60 254L61 252L55 244L54 240L48 234L46 228L41 220L37 202L32 192L26 174L20 162L15 126L15 112L16 110L15 92L18 80L30 60L42 32L48 24L68 4L79 0Z',
  '-65': 'M278 0L294 12L299 18L307 24L315 32L324 44L325 50L332 66L333 72L340 92L341 102L340 148L336 160L334 178L332 182L331 190L322 220L318 238L310 250L299 252L300 254L300 268L306 304L320 334L326 344L342 360L359 372L360 374L360 402L107 402L106 390L109 386L109 384L135 366L155 358L152 334L145 326L114 322L90 316L86 314L78 306L75 300L74 296L75 280L73 274L68 268L67 264L69 254L62 248L60 242L65 232L65 228L64 226L53 220L47 212L47 206L54 192L72 168L72 166L69 164L69 162L73 160L65 152L65 150L69 146L61 138L62 134L61 132L62 116L67 98L56 96L50 76L59 58L71 40L84 24L93 16L119 4L123 0Z',
  90: 'M237 0L242 4L252 8L270 18L288 38L313 74L309 82L307 90L304 94L293 102L296 114L296 132L295 142L292 144L290 148L289 156L295 170L308 186L317 200L319 206L319 212L316 216L302 224L300 228L301 234L305 242L301 248L294 252L297 256L298 262L297 266L291 270L289 274L291 284L291 294L287 302L279 310L269 314L248 320L214 326L205 340L205 358L194 380L186 402L5 402L10 390L32 366L38 352L45 330L49 310L52 282L52 256L43 254L39 246L31 216L25 202L23 192L16 172L9 146L8 140L8 110L10 104L12 80L16 68L24 54L30 38L38 22L55 6L64 0Z',
  '-90': 'M289 0L303 6L309 10L323 22L332 34L340 52L343 70L347 82L352 106L351 134L346 166L341 186L330 218L328 228L328 236L319 254L308 256L308 282L311 310L315 330L325 360L328 366L350 390L355 402L174 402L172 394L169 390L165 378L156 360L155 340L146 326L112 320L91 314L81 310L73 302L69 292L69 284L71 274L69 270L63 266L62 262L63 254L65 252L59 248L55 242L59 234L60 228L58 224L44 216L42 214L41 210L41 206L44 198L65 170L71 156L70 148L68 144L65 142L65 132L64 130L64 114L67 102L60 98L54 92L54 90L46 74L51 64L69 38L75 34L87 22L107 12L122 0Z',
};
const SIL_YAWS = Object.keys(SIL).map(Number);
// The traced heads were cut flat at the top of their photos (MC, 6 Dec: "kesiliyor şak diye"). A dome closes each one:
// an ellipse as wide as the skull at its widest (in the top 110 px), centred there and reaching 22 px above the cut.
const DOME = {};
function dome(y) {
  if (DOME[y]) return DOME[y];
  const pts = [...SIL[y].matchAll(/(\d+) (\d+)/g)].map(m => [+m[1], +m[2]]);
  let best = { w: 0 };
  for (let h = 4; h <= 110; h += 2) {
    const xs = [];
    for (let i = 0; i < pts.length; i++) { const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length];
      if ((y1 - h) * (y2 - h) <= 0 && y1 !== y2) xs.push(x1 + (x2 - x1) * (h - y1) / (y2 - y1)); }
    const a = Math.min(...xs), b = Math.max(...xs);
    if (b - a > best.w) best = { w: b - a, a, b, h };
  }
  return (DOME[y] = `<ellipse cx="${(best.a + best.b) / 2}" cy="${best.h}" rx="${(best.w / 2 * .97).toFixed(1)}" ry="${best.h + 22}"/>`);
}
function pose(yaw) {
  const want = yaw ?? 0, y = SIL_YAWS.reduce((b, k) => (Math.abs(k - want) < Math.abs(b - want) ? k : b));
  return `<svg class="sil" viewBox="0 -40 360 480" preserveAspectRatio="xMidYMid meet" aria-hidden="true"><g mask="url(#sil-mask)"><path d="${SIL[y]}"/>${dome(y)}</g></svg>`;
}
// The neck fade, once for the page (ids must be unique, so the tiles share these defs).
addHTML(`<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
  <linearGradient id="sil-fade" gradientUnits="userSpaceOnUse" x1="0" y1="308" x2="0" y2="414"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
  <mask id="sil-mask" maskUnits="userSpaceOnUse" x="0" y="-40" width="360" height="480"><rect y="-40" width="360" height="480" fill="url(#sil-fade)"/></mask></defs></svg>`);

// The video tile's turn arrow (MC, 6 Dec): only the near half of the orbit, drawn as a solid band around the head with
// a thickness toward the viewer (+z), arrowhead included. Seen from a little above, so the band's top shows as a
// lighter face. The far, dotted half is gone.
const TURN_SVG = (() => {
  const cx = 60, cy = 17, k = .26, R = 54, T = 6, H = 6, Hh = 10.5, a0 = 18, a1 = 132, tip = 164;
  const P = (r, a, dy) => [cx + r * Math.cos(a * Math.PI / 180), cy + r * Math.sin(a * Math.PI / 180) * k + dy];
  const arc = (r, from, to, dy, n = 24) => Array.from({ length: n + 1 }, (_, i) => P(r, from + (to - from) * i / n, dy(i / n)));
  const d = pts => 'M' + pts.map(q => q[0].toFixed(1) + ' ' + q[1].toFixed(1)).join('L') + 'Z';
  const up = () => -H / 2, dn = () => H / 2, hu = u => -Hh * (1 - u), hl = u => Hh * u;   // head edges, base to tip
  return `<svg class="turn" viewBox="0 0 120 40" aria-hidden="true">`
    + `<path class="side" d="${d([...arc(R, a0, a1, up), ...arc(R - T, a1, a0, up)])}"/>`
    + `<path class="side" d="${d([...arc(R, a1, tip, hu, 12), ...arc(R - T, tip, a1, u => hu(1 - u), 12)])}"/>`
    + `<path class="top" d="${d([...arc(R, a0, a1, up), ...arc(R, a1, a0, dn)])}"/>`
    + `<path class="top" d="${d([...arc(R, a1, tip, hu, 12), ...arc(R, tip, a1, hl, 12)])}"/></svg>`;
})();

// Status icons (MC, 5 Dec): check = fits, dash = usable, cross = does not fit, up arrow = uploading.
const sv = (d, cls = '') => `<svg viewBox="0 0 16 16" class="${cls}"><path d="${d}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON = {
  ok: sv('M3 8.5l3 3 7-7'),
  usable: sv('M3.5 8h9'),
  notOk: sv('M4 4l8 8M12 4l-8 8'),
  uploading: sv('M8 13.5V3M3.8 7.2L8 3l4.2 4.2', 'up'),
  checking: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/></svg>',
  attention: '<svg viewBox="0 0 16 16"><path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>',
};
// Menu item icons, 18 px line drawings.
const MI = {
  shrink: '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 7V2.5H7M15.5 11v4.5H11"/><path d="M10.5 3.5h4v4M3.5 10.5v4h4" opacity=".45"/><path d="M14.5 3.5L10 8M3.5 14.5L8 10"/></svg>',
  clip: '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4.5" width="14" height="9" rx="2"/><path d="M11 4.5v9" stroke-dasharray="1.6 2"/></svg>',
  other: '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6.5h9.5l-3-3M15 11.5H5.5l3 3"/></svg>',
  remove: '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 5h11M7 5V3.5h4V5M5 5l.8 9.5h6.4L13 5"/></svg>',
};
const mb = b => (b / 1048576).toLocaleString('tr-TR', { maximumFractionDigits: 1 });
const TURN = [60, 45, 30, 15, 0, -15, -30, -45, -60];   // video tile frames, right to left
const FRAMES = [66, 54, 42, 30, 18, 6, -6, -18, -30, -42, -54, -66];   // the 12 frames read from the video for a slot
const PICT = '<svg viewBox="0 0 22 22" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="16" height="14" rx="2.5"/><circle cx="8" cy="9" r="1.6"/><path d="M3.5 16l5-4.5 3.5 3 2.5-2 4 3.5"/></svg>';
const FILM = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="3" width="12" height="10" rx="2"/><path d="M5 3v10M11 3v10M2 6.5h3M2 9.5h3M11 6.5h3M11 9.5h3"/></svg>';
const ARROW = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 8h10M9 4.5L12.5 8 9 11.5"/></svg>';
const STACK = '<svg viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="5" width="11" height="14" rx="2"/><path d="M4 16V5a2 2 0 0 1 2-2h8"/><circle cx="11.5" cy="10.5" r="2"/><path d="M8.5 16.5c.6-1.6 1.6-2.4 3-2.4s2.4.8 3 2.4"/></svg>';

function slot(id, small) {
  const d = scene[id], t = S.upload.slots[id], isVideo = id === 'video';
  const filled = !['empty', 'tooLarge', 'tooLong', 'tooBig', 'searching', 'noFrame', 'videoUnreadable'].includes(d.state);
  const cls = ['slot', small && 'small', filled && 'filled', d.state === 'error' && 'error', d.state === 'moving' && 'moving'].filter(Boolean).join(' ');
  let status = '', extra = '', actions = '', menu = '';
  if (d.state === 'empty') actions = `<span class="pair"><button class="btn btn-small btn-cam" data-act="choose">${FILE_ICON}${isVideo ? S.upload.chooseVideo : S.upload.choose}</button>`
    + (HAS_CAM && !isVideo ? `<button class="btn btn-small btn-cam" data-act="camera">${CAM_ICON}${S.upload.takePhoto}</button>` : '') + '</span>';
  // Too large or too long: the tile says so in a line; the choices sit in a menu.
  // A video short enough but too big (tooBig) is compressed and keeps every second; a too long one can only be clipped.
  if (d.state === 'tooLarge' || d.state === 'tooLong' || d.state === 'tooBig') {
    const big = d.state === 'tooLarge', heavy = d.state === 'tooBig', M = S.upload.menu;
    status = `<span class="status">${ICON.attention}${big || heavy ? S.upload.tooLargeLabel : S.upload.tooLongLabel}</span>`;
    extra = `<p class="msg">${big || heavy ? fill(S.upload.tooLargeShort, { size_mb: mb(d.bytes), max_mb: (heavy ? LIMITS.video : LIMITS.photo).max_bytes / 1048576 })
      : fill(S.upload.tooLongShort, { seconds: d.seconds, max_s: LIMITS.video.max_seconds })}</p>`;
    actions = `<button class="btn btn-small" aria-haspopup="menu" aria-expanded="false" data-menu="${id}">${S.upload.manage}</button>`;
    const item = (icon, title, note, act) => `<button role="menuitem" data-act="${act}">${icon}<span>${title}</span><small>${note}</small></button>`;
    menu = `<div class="menu" role="menu" id="menu-${id}" hidden>
      <span class="menu-head">${big ? fill(S.upload.tooLarge, { size_mb: mb(d.bytes) }) : heavy ? fill(S.upload.bigVideo, { size_mb: mb(d.bytes) }) : fill(S.upload.tooLong, { seconds: d.seconds, max_s: LIMITS.video.max_seconds })}</span>
      ${big ? item(MI.shrink, S.upload.shrink, fill(M.shrinkNote, { size_mb: 4 }), 'shrink') : heavy ? item(MI.shrink, S.upload.compress, M.compressNote, 'compress')
        : item(MI.clip, S.upload.clip, fill(M.clipNote, { max_s: LIMITS.video.max_seconds }), 'clip')}
      ${item(MI.other, big ? M.chooseOther : M.chooseOtherVideo, M.chooseOtherNote, 'choose')}
      ${item(MI.remove, S.upload.remove, M.removeNote, 'drop')}
    </div>`;
  }
  if (d.state === 'uploading') { status = `<span class="status">${ICON.uploading}${S.upload.uploading} %${Math.round(d.progress * 100)}</span>`; extra = `<div class="bar"><i style="width:${d.progress * 100}%"></i></div>`; }
  // Shrinking, compressing or clipping in the browser: the video counts its seconds, the tab must stay open.
  if (d.state === 'working') {
    const W = S.upload.work;
    status = `<span class="status">${ICON.checking}${W[d.mode]}</span>`;
    if (d.total) extra = `<div class="bar"><i style="width:${d.done / d.total * 100}%"></i></div><p class="tiny muted" style="margin:0">${fill(W.progress, { done: d.done, total: d.total })} · ${W.keepOpen}</p>`;
  }
  // The browser could not do it: nothing was sent; another file or (for the video) none at all.
  if (d.state === 'failed') {
    status = `<span class="status failed">${ICON.notOk}${S.upload.notSent}</span>`;
    extra = `<p class="msg">${S.upload.fail[d.why]}</p>`;
    actions = `<button class="btn btn-small" data-act="choose">${isVideo ? S.upload.menu.chooseOtherVideo : S.upload.menu.chooseOther}</button><button class="link" data-act="remove">${S.upload.remove}</button>`;
  }
  if (d.state === 'checking') status = `<span class="status">${ICON.checking}${S.upload.checking}</span>`;
  // "Uygun" sits on the picture's top right as a chip with a green tick (MC, 6 Dec), not beside the name.
  if (d.state === 'warning') { status = `<span class="status">${ICON.usable}${S.upload.usable}</span>`; extra = `<p class="msg">${d.message}</p>`; }
  if (d.state === 'error') { status = `<span class="status failed">${ICON.notOk}${S.upload.notOk}</span>`; extra = `<p class="msg">${d.message}</p>`; }
  if (d.state === 'ok' && d.message) extra = `<p class="msg">${d.message}</p>`;
  if (['ok', 'warning', 'error'].includes(d.state) && d.bytes)
    actions = `<span class="tiny muted">${d.type} · ${d.bytes < 1048576 ? Math.max(1, Math.round(d.bytes / 1024)) + ' KB' : mb(d.bytes) + ' MB'}</span><span style="flex:1"></span><button class="link" data-act="choose">${S.upload.replace}</button><button class="link" data-act="remove">${S.upload.remove}</button>`;
  // Refused before anything was kept (the server could not open it): another file, or empty the slot (QA, 6 Dec).
  if (d.state === 'error' && !d.bytes) actions = `<button class="btn btn-small" data-act="choose">${isVideo ? S.upload.menu.chooseOtherVideo : S.upload.menu.chooseOther}</button><button class="link" data-act="remove">${S.upload.remove}</button>`;
  // A frame from the video can stand in for a missing or weak required photo, when there is a video.
  const vid = scene.video, hasVideo = vid && ['ok', 'warning'].includes(vid.state) && !!videoFile;
  if (hasVideo && REQUIRED.includes(id) && ['empty', 'warning', 'error'].includes(d.state))
    actions = (d.state === 'empty' ? actions : '') + `<button class="btn btn-small btn-frame" data-act="frame">${FILM}${S.assist.fromVideo}</button>`
      + (d.state === 'empty' ? '' : `<span style="flex:1"></span><button class="link" data-act="choose">${S.upload.replace}</button>`);
  // The video's own editor, from its tile (live: while the file is in this tab).
  if (isVideo && ['ok', 'warning', 'tooLong', 'tooBig'].includes(d.state) && (videoFile || local.video?.file))
    actions = `<button class="btn btn-small" data-act="vedit">${S.upload.videoEdit.edit}</button>` + actions;
  if (d.suggest) {
    const R = S.upload.relocate, to = S.upload.slots[d.suggest.to].name;
    extra += `<div class="suggest"><p>${ARROW}${fill(d.suggest.swap ? R.swapAsk : R.moveAsk, { to })}</p>
      <div class="row"><button class="btn btn-small" data-act="move">${d.suggest.swap ? R.swap : R.move}</button><button class="link" data-act="keep">${R.keep}</button></div></div>`;
  }
  // Frame search, in the tile: the count of frames read, then the sheet; or why there is no frame.
  if (d.state === 'searching') { status = `<span class="status">${ICON.checking}${S.assist.searching}</span>`;
    extra = `<div class="bar"><i style="width:${d.read / FRAMES.length * 100}%"></i></div><p class="tiny muted" style="margin:0">${fill(S.assist.searchCount, { n: d.read, total: FRAMES.length })}</p>`; actions = ''; }
  if (d.state === 'noFrame' || d.state === 'videoUnreadable') {
    const none = d.state === 'noFrame';
    status = `<span class="status failed">${ICON.notOk}${none ? S.assist.noFrameTitle : S.assist.videoUnreadableTitle}</span>`;
    extra = `<p class="msg">${none ? fill(S.assist.noFrame, { slot: t.name.toLocaleLowerCase('tr') }) : S.assist.videoUnreadable}</p>`;
    actions = `<button class="btn btn-small" data-act="choose">${S.upload.choose}</button>` + (HAS_CAM ? `<button class="btn btn-small btn-cam" data-act="camera">${CAM_ICON}${S.upload.takePhoto}</button>` : '');
  }
  if (d.state === 'moving') status = `<span class="status">${ICON.uploading}${S.upload.relocate.moving}</span>`;
  let pic = pose(YAW[id]);
  if (d.preview) pic = `<img class="face" src="${d.preview}" alt="">`;
  else if (!isVideo && filled && d.yaw !== undefined) pic = pose(d.yaw);
  if (isVideo && !d.preview) pic = `${pose(0)}${TURN_SVG}`
    + (filled && d.seconds ? `<span class="chip len">${d.seconds} sn</span>` : '');
  if (isVideo && d.preview && filled && d.seconds) pic += `<span class="chip len">${d.seconds} sn</span>`;
  if (filled && !isVideo && d.yaw_deg !== undefined && IMG) pic += `<span class="chip ang">${ang(d.yaw_deg)}</span>`;
  if (d.state === 'empty' && (id === 'right90' || id === 'left90')) pic += `<span class="chip sug">${S.upload.suggested}</span>`;   // a ready pose
  if (d.state === 'ok') pic += `<span class="chip okc">${ICON.ok}${S.upload.ok}</span>`;
  return `<article class="${cls}" data-slot="${id}">
    <div class="pose">${pic}</div>
    <div class="meta">
      <div class="name"><h3 class="h3">${t.name}</h3>${status}</div>
      ${filled || d.state.startsWith('too') || ['noFrame', 'videoUnreadable'].includes(d.state) ? '' : `<p class="small muted" style="margin:0">${t.hint}</p>`}
      ${extra}
      <div class="actions">${actions}</div>
    </div>
    ${menu}
  </article>`;
}

// The measured angle in words: front within 7°; contract yaw_deg < 0 → "Yaklaşık {d}° sağ", > 0 → "sol".
const X = S.upload.extras;
const ang = y => Math.abs(y) <= 7 ? X.front : fill(y < 0 ? X.right : X.left, { d: Math.round(Math.abs(y)) });
// A photo from below (MC, 5 Dec: an ordinary extra, for the nostrils and the columella): QC pitch_deg ≥ 25 (positive when
// the nose points up, the camera below) and |yaw_deg| ≤ 30 → "Alttan"; otherwise the yaw chip.
const chipOf = x => x.pitch_deg >= 25 && Math.abs(x.yaw_deg) <= 30 ? X.below : ang(x.yaw_deg);
const BELOW = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 13.5V5M4.5 8.5L8 5l3.5 3.5"/><path d="M3 2.5h10" opacity=".5"/></svg>';
const near = y => Object.keys(IMG).map(Number).reduce((b, k) => (Math.abs(k - y) < Math.abs(b - y) ? k : b));
const PLUS = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M8 2.5v11M2.5 8h11"/></svg>';
// An extra photo as a tile of the same grid: its photo, the measured angle on it, the state, and Kaldır.
function xslot(x, i) {
  const bad = x.state === 'noFace', name = `${X.asExtra} ${i + 1}`;
  const pic = x.preview ? `<img class="face" src="${x.preview}" alt="">` : x.pic === null ? `<span class="pict">${PICT}</span>`
    : pose(x.pic);
  const status = x.state === 'uploading' ? `<span class="status">${ICON.uploading}${S.upload.uploading} %${Math.round(x.progress * 100)}</span>`
    : x.state === 'checking' ? `<span class="status">${ICON.checking}${X.measuring}</span>`
    : x.state === 'ok' ? ''
    : `<span class="status${bad ? ' failed' : ''}">${bad ? ICON.notOk : ICON.usable}${X[x.state]}</span>`;
  const extra = (x.state === 'uploading' ? `<div class="bar"><i style="width:${x.progress * 100}%"></i></div>` : '')
    + (bad || x.state === 'duplicate' ? `<p class="msg">${X.unused}</p>` : '');
  return `<article class="slot small filled${bad ? ' error' : ''}" data-slot="extra">
    <div class="pose">${pic}${x.state === 'ok' ? `<span class="chip ang">${chipOf(x)}</span>` + `<span class="chip okc">${ICON.ok}${S.upload.ok}</span>` : ''}</div>
    <div class="meta"><div class="name"><h3 class="h3">${name}</h3>${status}</div>${extra}
      <div class="actions"><span style="flex:1"></span><button class="link" data-x-remove="${i}" aria-label="${fill(X.removeOne, { name })}">${S.upload.remove}</button></div>
    </div></article>`;
}
// The last tile adds extras: the same two buttons as an empty slot (MC, 6 Dec), several files at once, or a drop.
// The + area itself is a button for Fotoğraf seç too (MC, 6 Dec); each file then gets a tile of its own.
const addTile = () => `<article class="slot small add" id="x-drop" data-slot="extra">
    <button type="button" class="pose" data-x-add aria-label="${X.add}, ${S.upload.choose}"><span class="plus">${PLUS}</span></button>
    <div class="meta"><div class="name"><h3 class="h3">${X.add}</h3></div><p class="small muted" style="margin:0">${X.addHint}</p>
      <div class="actions"><span class="pair"><button class="btn btn-small btn-cam" data-x-add>${FILE_ICON}${S.upload.choose}</button>`
    + (HAS_CAM ? `<button class="btn btn-small btn-cam" data-act="camera">${CAM_ICON}${S.upload.takePhoto}</button>` : '') + `</span></div>
    </div></article>`;
function renderExtras() {
  $('#x-count').textContent = extras.length ? fill(X.count, { n: extras.length }) : '';
  $('#x-lead').textContent = S.upload.optionalLead;
  $('#x-hint').innerHTML = BELOW + `<span>${X.belowHint}</span>`;
  $('#x-video').innerHTML = FLOW ? '' : FILM + `<span>${X.video}</span>`;
}
// The draft: an added file uploads, then the QC measures its angle. The app sends it to the extras endpoint.
function addExtra(pic, file) {
  if (file) sendExtra(file);   // the API's extras
}
document.addEventListener('click', e => {
  const r = e.target.closest('[data-x-remove]'); if (r) { const x = extras[+r.dataset.xRemove]; if (x?.preview?.startsWith('blob:')) URL.revokeObjectURL(x.preview); removeExtra(+r.dataset.xRemove); }
  if (e.target.closest('[data-x-add]')) xpicker.click();   // several files at once; each one is uploaded and measured
}, sig);
document.addEventListener('dragover', e => { const z = e.target.closest?.('#x-drop'); if (z) { e.preventDefault(); z.classList.add('over'); } }, sig);
document.addEventListener('dragleave', e => e.target.closest?.('#x-drop')?.classList.remove('over'), sig);
document.addEventListener('drop', e => { const z = e.target.closest?.('#x-drop'); if (!z) return; e.preventDefault(); z.classList.remove('over');
  [...e.dataTransfer.files].forEach(f => addExtra(null, f)); }, sig);
const xpicker = Object.assign(document.createElement('input'), { type: 'file', multiple: true, hidden: true, accept: 'image/jpeg,image/png,image/heic,.heic' });
add(xpicker);
xpicker.onchange = () => { [...xpicker.files].forEach(f => addExtra(null, f)); xpicker.value = ''; };

// Tip icons, in the order of upload.tips: light, neutral face, no glasses, fill the frame, phone at eye level.
const TIP = [
  '<svg viewBox="0 0 18 18"><circle cx="9" cy="9" r="3.2"/><path d="M9 1.8v1.8M9 14.4v1.8M1.8 9h1.8M14.4 9h1.8M3.9 3.9l1.3 1.3M12.8 12.8l1.3 1.3M3.9 14.1l1.3-1.3M12.8 5.2l1.3-1.3"/></svg>',
  '<svg viewBox="0 0 18 18"><circle cx="9" cy="9" r="7"/><path d="M6.4 7.2v.4M11.6 7.2v.4M6.2 11.6h5.6"/></svg>',
  '<svg viewBox="0 0 18 18"><circle cx="5.2" cy="10" r="2.7"/><circle cx="12.8" cy="10" r="2.7"/><path d="M7.9 10h2.2M2.5 2.5l13 13"/></svg>',
  '<svg viewBox="0 0 18 18"><path d="M2 6V2.5h3.5M12.5 2.5H16V6M16 12v3.5h-3.5M5.5 15.5H2V12"/><ellipse cx="9" cy="9" rx="3.6" ry="4.6"/></svg>',
  '<svg viewBox="0 0 18 18"><rect x="5.5" y="2" width="7" height="14" rx="1.8"/><path d="M1.5 7h2.5M14 7h2.5" stroke-dasharray="1.4 1.6"/></svg>',
];
// Each tile's last picture and text: a tile that changed eases in, the rest stay still (redraws come often while uploading).
const seen = {};
function settle() {
  for (const el of document.querySelectorAll('.slot[data-slot]')) {
    const id = el.dataset.slot, d = scene[id]; if (!d) continue;   // extra tiles keep still
    const pic = (d.preview || '') + '|' + (d.yaw ?? ''), meta = d.state + '|' + (d.message || '');
    if (seen[id]) { if (seen[id].pic !== pic) el.classList.add('enter-pic'); if (seen[id].meta !== meta) el.classList.add('enter-meta'); }
    seen[id] = { pic, meta };
  }
}

/* ---------- Step by step (the default; ?flow=list for the tiles alone) ---------- */
// Step by step is the upload screen now (MC, 6 Dec: "eskiyi kaldır, flow default"). The drafts' review view ?flow=list
// is not in the app.
const FLOW = true;
const G = S.upload.guided;
let gView = 'guide', gStep = 0, gAuto = true, gMore = false, gLast = '';   // gAuto: the step follows the first missing photo
const gDone = {}, CHECK = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>';
const isDone = id => ['ok', 'warning'].includes(scene[id]?.state);
// The ready card says which 90° profile is missing and what that costs (DECISIONS 35, design for the app, MC reviews):
// "Sağ profil yok: …", "Sol profil yok: …", or "Profil yok: …" when both are; nothing once both are in.
const noProfile = () => { const miss = ['right90', 'left90'].filter(id => !isDone(id)); return miss.length ? G.noProfile[miss.length > 1 ? 'both' : miss[0]] : ''; };
const STEPS = [...REQUIRED, 'right90', 'left90'], gSkip = {};
const isBusy = id => ['uploading', 'checking', 'working', 'searching', 'moving'].includes(scene[id]?.state);
// The help: the old tips card's lines and the limits, one hover away.
// The pop opens under its "?" wherever the title ends, and slides back only as far as the row's edge needs.
function placeHelp(h) {
  const row = h.parentElement, pop = h.querySelector('.pop'); if (!row || !pop) return;
  const x = h.getBoundingClientRect().left - row.getBoundingClientRect().left - 12;
  h.style.setProperty('--pop-x', Math.max(0, Math.min(x, row.clientWidth - pop.offsetWidth)) + 'px');
}
for (const ev of ['pointerenter', 'focusin']) document.addEventListener(ev, e => { const h = e.target.closest?.('.help'); if (h) placeHelp(h); }, { capture: true, signal: life.signal });
const helpHTML = () => `<span class="help"><button type="button" aria-label="${G.help}">?</button><span class="pop" role="tooltip"><b>${S.upload.tipsTitle}</b>
  <ul>${S.upload.tips.map((t, i) => `<li>${TIP[i] || TIP[0]}<span>${t}</span></li>`).join('')}</ul>
  <span class="lim">${S.upload.limits.photo}: JPEG, PNG, HEIC · ${fill(S.upload.limits.maxSize, { max_mb: LIMITS.photo.max_bytes / 1048576 })}</span></span></span>`;
const picOf = id => scene[id]?.preview || previews[id];
// The slot's own handling inside the step card (MC, 6 Dec: every input and how it is handled): the tile's status line,
// message, offers and menu, taken from slot() so both views say the same. Its menu gets its own id (the tiles keep theirs).
function gManage(id) {
  const d = scene[id], vid = scene.video, hasVideo = vid && ['ok', 'warning'].includes(vid.state) && !!videoFile;
  if (d.state === 'empty') return '';   // nothing to handle yet; the frame from the video is a card button
  const tmp = document.createElement('div');
  tmp.innerHTML = slot(id).replace(`id="menu-${id}"`, `id="menu-g-${id}"`).replace(`data-menu="${id}"`, `data-menu="g-${id}"`);
  const meta = tmp.querySelector('.meta'), menu = tmp.querySelector('.menu');
  meta.querySelector('.h3')?.remove(); meta.querySelector(':scope > p.small.muted')?.remove(); meta.querySelector('[data-act="frame"]')?.remove();
  if (isDone(id) && gRedo !== id) meta.querySelectorAll('.actions > [data-act="choose"]').forEach(b => b.remove());   // "Değiştir" is the card's own button
  return `<div class="slot g-manage" data-slot="${id}">${meta.outerHTML}${menu ? menu.outerHTML : ''}</div>`;
}
// A frame from the video already chosen can fill this step (the same rule as the tile's button).
const FLASH_OFF = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 2L4.5 11H9l-1 7 6.5-9H10l1-7z"/><path d="M3 3l14 14"/></svg>';
const FLASH_ON = '<svg viewBox="0 0 20 20" fill="currentColor" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" aria-hidden="true"><path d="M11 2L4.5 11H9l-1 7 6.5-9H10l1-7z"/></svg>';
const FLIP_ICON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 8.5a6.5 6.5 0 0 1 11.6-3.2M16.5 11.5a6.5 6.5 0 0 1-11.6 3.2"/><path d="M15.5 2v3.5H12M4.5 18v-3.5H8"/></svg>';
let camFlash = false;   // the flash stays as it was set, shot to shot
const gFrameOk = id => { const v = scene.video; return v && ['ok', 'warning'].includes(v.state) && !!videoFile && ['empty', 'warning', 'error'].includes(scene[id].state); };
function gPose(id) {
  const pic = picOf(id), done = isDone(id);
  const inner = pic ? `<span class="photo" style="background-image:url(${pic})"></span>` : pose(YAW[id]) + `<span class="g-drop">${G.drop}</span>`;
  return `<div class="g-pose${done ? ' done' : ''}">${inner}${scene[id]?.state === 'ok' ? `<span class="chip okc">${ICON.ok}${S.upload.ok}</span>` : ''}</div>`;
}
/* The camera in place. One finder element lives across redraws, so the video never restarts; it is moved into the
   card's pose area each time the card is drawn. Frames are read in this tab (vision.js, the app's own check) and
   never leave it. The ring: the app's 60 ticks round a 4:5 oval; the side to turn toward lights up; all checks
   passed, a 1.5 s sweep runs red, yellow, green and the shot is taken. Çek always works. */
const MEASURED = { front: 0, right45: -39, left45: 39 };   // pose.ts MEASURED_YAW: MediaPipe reads 45° as about 39°
const BACK_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.5 8h-10M7 4.5L3.5 8 7 11.5"/></svg>';
const SHUTTER = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="9" cy="9" r="7"/><circle cx="9" cy="9" r="4" fill="currentColor" stroke="none"/></svg>';
let cam = null, gCur = null, gRedo = null, visionP = null, gCamErr = false;
function ringSvg(w, h, cue) {
  let a = w * 0.31, b = a * 1.25;
  if (b > h * 0.4) { b = h * 0.4; a = b / 1.25; }
  const cx = w / 2, cy = h * 0.46, A = a + 6, B = b + 6, f = n => n.toFixed(1);
  let o = `<path class="dim" fill-rule="evenodd" d="M0 0H${f(w)}V${f(h)}H0Z M${f(cx - a)} ${f(cy)} a${f(a)} ${f(b)} 0 1 0 ${f(2 * a)} 0 a${f(a)} ${f(b)} 0 1 0 ${f(-2 * a)} 0Z"/>`;
  for (let i = 0; i < 60; i++) {
    const deg = i * 6, r = deg * Math.PI / 180, sx = Math.sin(r), sy = Math.cos(r), px = cx + A * sx, py = cy - B * sy;
    let nx = sx / A, ny = -sy / B; const l = Math.hypot(nx, ny); nx /= l; ny /= l;
    const off = Math.min(Math.abs(deg - cue.at), 360 - Math.abs(deg - cue.at));
    o += `<line class="tk${cue.half && off <= cue.half ? ' cue' : ''}" style="--i:${i}" x1="${f(px + nx * 2)}" y1="${f(py + ny * 2)}" x2="${f(px + nx * 12)}" y2="${f(py + ny * 12)}"/>`;
  }
  return o;
}
function drawRing(cue = cam?.cue || { at: 0, half: 0 }) {
  if (!cam) return; cam.cue = cue;
  const r = cam.el.getBoundingClientRect(); if (!r.width) return;
  cam.svg.setAttribute('viewBox', `0 0 ${r.width} ${r.height}`); cam.svg.innerHTML = ringSvg(r.width, r.height, cue);
}
const say = t => { if (cam) cam.hint = t; const el = $('#g-hint'); if (el) el.textContent = t; };
async function camOpen() {
  if (cam) return;
  const el = document.createElement('div'); el.className = 'g-finder';
  el.innerHTML = `<video playsinline muted autoplay aria-label="${S.capture.camera}"></video><img class="still" alt="" hidden><svg class="ring" aria-hidden="true"></svg><span class="flash"></span><div class="g-ctl"><button type="button" class="g-ic" data-g-flip aria-label="${S.capture.flip}" hidden>${FLIP_ICON}</button><button type="button" class="g-ic" data-g-flash aria-pressed="false" aria-label="${S.capture.flash}">${FLASH_OFF}</button></div>`;
  cam = { el, video: el.querySelector('video'), svg: el.querySelector('svg'), still: el.querySelector('.still'), shot: null, hint: '', hold: 0, timer: 0, cue: { at: 0, half: 0 }, facing: 'user', flash: camFlash, canFlip: false };
  new ResizeObserver(() => drawRing()).observe(el);
  renderGuide();
  try { await camStart(); }
  catch { gCamErr = true; camClose(); return; }
  if (!cam) { return; }
  // The switch to the rear camera is for phones only (MC, 6 Dec): a computer has no rear camera to turn to.
  if (matchMedia('(pointer: coarse)').matches) navigator.mediaDevices.enumerateDevices().then(d => { if (cam && d.filter(x => x.kind === 'videoinput').length > 1) { cam.canFlip = true; camCtl(); } }).catch(() => {});
  camLoop();
}
// The stream for the side in use (cam.facing); a switch stops the old one first. The torch is the rear camera's light,
// where the browser lets a page switch it on.
async function camStart() {
  const c = cam; c.stream?.getTracks().forEach(t => t.stop());
  const stream = await requestCamera({ video: { facingMode: c.facing, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false });
  if (cam !== c) { stream.getTracks().forEach(t => t.stop()); return; }
  c.stream = stream; c.track = stream.getVideoTracks()[0];
  c.torch = !!c.track?.getCapabilities?.().torch;
  c.el.classList.toggle('rear', c.facing === 'environment');
  c.video.srcObject = stream; c.video.play().catch(() => {});
  camCtl();
}
// Which of the two round buttons show: the flash, except on a rear camera with no torch to fire; the switch on phones.
function camCtl() {
  if (!cam) return;
  const fl = cam.el.querySelector('[data-g-flash]'), fp = cam.el.querySelector('[data-g-flip]');
  fl.hidden = cam.facing === 'environment' && !cam.torch;
  fl.setAttribute('aria-pressed', String(cam.flash)); fl.innerHTML = cam.flash ? FLASH_ON : FLASH_OFF;
  fp.hidden = !cam.canFlip;
}
document.addEventListener('click', async e => {
  if (!cam) return;
  if (e.target.closest('[data-g-flash]')) { cam.flash = camFlash = !cam.flash; camCtl(); }
  if (e.target.closest('[data-g-flip]') && !cam.shot) {
    const was = cam.facing; holdOff(); cam.facing = was === 'user' ? 'environment' : 'user';
    try { await camStart(); } catch { if (cam) { cam.facing = was; await camStart().catch(() => {}); } }
  }
}, sig);
// The flash (MC, 6 Dec): the rear camera's torch where it has one; otherwise (front camera, computer) the screen turns
// white. The frame is taken only once the camera has seen the light: three video frames after it is on and at least
// 250 ms (350 ms for the torch) for the exposure to settle, never more than 900 ms. Returns the switch to turn it off.
async function flashOn() {
  const c = cam; let off;
  if (c.facing === 'environment' && c.torch) {
    await c.track.applyConstraints({ advanced: [{ torch: true }] }).catch(() => {});
    off = () => c.track.applyConstraints({ advanced: [{ torch: false }] }).catch(() => {});
  } else {
    const w = document.createElement('div'); w.className = 'screen-flash'; document.body.append(w);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));   // on the screen
    off = () => { w.classList.add('out'); setTimeout(() => w.remove(), 320); };
  }
  const floor = c.facing === 'environment' ? 350 : 250, t0 = performance.now(), v = c.video;
  await Promise.race([new Promise(r => { let n = 0;
    const tick = () => (++n >= 3 && performance.now() - t0 >= floor) ? r() : v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : setTimeout(tick, 40);
    tick(); }), new Promise(r => setTimeout(r, 900))]);
  return off;
}
function camClose() {
  if (!cam) return;
  clearTimeout(cam.timer); clearTimeout(cam.hold);
  cam.stream?.getTracks().forEach(t => t.stop()); if (cam.shot) URL.revokeObjectURL(cam.shot.url);
  cam = null; renderGuide();
}
function holdOff() { if (!cam?.hold) return; clearTimeout(cam.hold); cam.hold = 0; cam.el.classList.remove('ready', 'sweep'); }
// One reading about four times a second: the hint, the cue on the ring, and the automatic shot after a calm 1.5 s.
async function camLoop() {
  if (!cam || cam.shot) return;
  const id = camId(), v = cam.video;
  if (id && v.readyState >= 2 && v.videoWidth) {
    visionP ??= vision().catch(() => null);
    const V = await visionP, c = cam.small ??= document.createElement('canvas'), k = 480 / Math.max(v.videoWidth, v.videoHeight);
    c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k); c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
    const a = V ? await V.analyze(c) : null;
    if (!cam || cam.shot || camId() !== id) { if (cam && !cam.shot) cam.timer = setTimeout(camLoop, 250); return; }
    const A = S.assist.guide;
    if (!a || !a.faceCount) { holdOff(); say(/90$/.test(id) ? A.profile : A.noFace); drawRing({ at: 0, half: 0 }); }
    else if (a.faceCount > 1) { holdOff(); say(A.oneFace); drawRing({ at: 0, half: 0 }); }
    else if (id === 'extra') { holdOff(); say(S.capture.guides.extra); drawRing({ at: 0, half: 0 }); cam.el.classList.add('ready'); }   // any angle: no automatic shot
    else {
      const delta = a.yaw - MEASURED_ALL[id], tol = /90$/.test(id) ? 9 : 5;   // a profile reads less steadily   // above the target: turn left, the cue lights the left of the mirror
      if (Math.abs(delta) <= tol) {
        say(A.hold);
        if (!cam.hold) { drawRing({ at: 0, half: 0 }); cam.el.classList.add('ready'); requestAnimationFrame(() => cam?.el.classList.add('sweep')); cam.hold = setTimeout(shoot, 1500); }
      } else { holdOff(); say(delta > 0 ? A.turnLeft : A.turnRight); drawRing({ at: (delta > 0) !== (cam.facing === 'environment') ? 270 : 90, half: Math.min(45, Math.abs(delta) * 2.5) }); }
    }
  }
  if (cam && !cam.shot) cam.timer = setTimeout(camLoop, 250);
}
async function shoot() {
  if (!cam || cam.shot || cam.firing || !cam.video.videoWidth) return;
  clearTimeout(cam.hold); clearTimeout(cam.timer); cam.hold = 0;
  cam.firing = true; const lit = cam.flash ? await flashOn() : null; if (cam) cam.firing = false;
  if (!cam) { lit?.(); return; }
  const v = cam.video, c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext('2d').drawImage(v, 0, 0); lit?.();
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', .92)); if (!cam) return;
  cam.shot = { blob, url: URL.createObjectURL(blob) }; playShutter();
  // The flash plays once: the class goes when it ends, or moving the finder into the next card would replay it.
  const fl = cam.el.querySelector('.flash'); fl.classList.remove('go'); void fl.offsetWidth; fl.classList.add('go'); fl.addEventListener('animationend', () => fl.classList.remove('go'), { once: true });
  setTimeout(() => fl.classList.remove('go'), 500);
  cam.el.classList.remove('ready', 'sweep'); cam.el.classList.add('review'); cam.still.src = cam.shot.url; cam.still.hidden = false;
  say(''); renderGuide(); csFoot();
}
function useShot() {
  const id = camId(); if (!cam?.shot || !id) return;
  const { blob, url } = cam.shot, file = new File([blob], `${id}.jpg`, { type: 'image/jpeg' });
  if (id !== 'extra') previews[id] = url;
  cam.shot = null; cam.still.hidden = true; cam.el.classList.remove('review'); gRedo = null;
  if (id === 'extra') sendExtra(file); else take(id, file);
  if (camSheet) return closeSheet(camSheet.el, { remove: true });   // the panel's job is done; closing it stops the camera
  renderGuide(); camLoop();
}
function retake() {
  if (!cam?.shot) return; URL.revokeObjectURL(cam.shot.url);
  cam.shot = null; cam.still.hidden = true; cam.el.classList.remove('review'); renderGuide(); csFoot(); camLoop();
}
// A step, the camera, the shot or the view changing is drawn as one soft move (MC, 6 Dec: "sayfa yenileniyor gibi"):
// the card, the picture, the words and the buttons keep their places and cross-fade. Redraws inside one state (an
// upload's progress) stay instant. A later redraw wins over a move that has not drawn yet.
let gKey = '', gTok = 0, gPills = '';
// The band sits on the current pill; with none current (all three in) it narrows away where it was.
function glide() {
  const ol = $('#g-steps'), on = $('#g-steps [aria-current]'); if (!ol) return;
  for (const b of ol.querySelectorAll('button')) b.style.setProperty('--px', b.parentElement.offsetLeft + 'px');
  if (on) { ol.style.setProperty('--gx', on.parentElement.offsetLeft + 'px'); ol.style.setProperty('--gw', on.offsetWidth + 'px'); }
  else ol.style.setProperty('--gw', '0px');
  if (ol.classList.contains('still')) setTimeout(() => ol.classList.remove('still'), 60);   // no slide on the first draw
}
addEventListener('resize', () => FLOW && glide(), sig);
function gSwap(key, fn) {
  // A tab that draws no frames (in the background) would hold the move's callback; after 250 ms it simply applies.
  let did = false; const tok = ++gTok, run = () => { if (did || tok !== gTok) return; did = true; fn(); };
  const move = gKey && key !== gKey && document.startViewTransition && !document.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches
    && !document.querySelector('.scrim:not([hidden])');   // a page-wide snapshot would make an open panel blink
  // Steps ↔ tiles is a change of view: the old one fades out and the new one's parts rise in one after another
  // (MC, 6 Dec: "bir anda geliyorlar"), not a plain cross-fade.
  const view = move && gKey.split('|')[0] !== key.split('|')[0], root = document.documentElement;
  gKey = key;
  if (move) { if (view) root.classList.add('vt-view'); const vt = document.startViewTransition(run); vt.ready.catch(() => {}); vt.finished.catch(() => {}).finally(() => root.classList.remove('vt-view')); setTimeout(run, 400); } else run();   // an aborted move (back, a new move) is not an error (QA, 6 Dec)
}
function gFrame() {
  document.body.classList.add('guided');
  document.body.classList.toggle('v-guide', gView === 'guide');
  $('#guide').hidden = gView !== 'guide';
}
let gBoot = false;   // live: draw the steps only once the capture is read, so the first step does not flash before the right one
function renderGuide() {
  if (!gBoot || !life.on) return;
  if (!gKey) gFrame();
  // The list view's title carries the help and the way back to the steps.
  if (!$('#title').parentElement.classList.contains('t-row')) { const r = document.createElement('div'); r.className = 't-row'; $('#title').before(r); r.append($('#title')); }
  const row = $('#title').parentElement; row.querySelector('.help')?.remove(); row.insertAdjacentHTML('beforeend', helpHTML());
  // The way back to the steps, first thing on the tiles view (MC, 6 Dec: "üstte").
  if (!$('#to-guide')) $('.intro').insertAdjacentHTML('afterbegin', `<button type="button" class="btn btn-small to-guide" id="to-guide">${BACK_ICON}${G.stepByStep}</button>`);
  // A photo that just came in moves the steps on, once.
  for (const id of STEPS) { if (isDone(id) && gDone[id] === false && gView === 'guide') setTimeout(() => { gAuto = true; gMore = false; renderGuide(); }, 650); gDone[id] = isDone(id); }
  if (gView !== 'guide') return gSwap('list', () => { gFrame(); if ($('#extras-g').parentElement !== $('.page > div')) $('.page > div').append($('#extras-g')); });
  const at = gAuto ? gNext() : gStep, step = at >= STEPS.length && REQUIRED.every(isDone) ? STEPS.length : Math.min(at, STEPS.length - 1);
  const pills = `${STEPS.map((id, i) => `<li style="flex:1 1 0;min-width:0;display:flex"><button type="button" data-g-step="${i}" class="${isDone(id) ? 'done' : ''}${REQUIRED.includes(id) ? '' : ' opt'}${gSkip[id] && !isDone(id) ? ' skipped' : ''}" ${i === step ? 'aria-current="step"' : ''} style="width:100%">
    <span class="n">${isDone(id) ? CHECK : i + 1}</span><span>${S.upload.slots[id].name}</span></button></li>`).join('')}`;
  let html;
  if (step === STEPS.length) {
    gCur = null; if (cam && !camSheet) { cam.stream?.getTracks().forEach(t => t.stop()); clearTimeout(cam.timer); clearTimeout(cam.hold); cam = null; }   // all three in: the camera goes off
    html = `<section class="g-card">
      <div class="g-thumbs">${STEPS.map((id, i) => `<button type="button" data-g-step="${i}" style="${picOf(id) ? `background-image:url(${picOf(id)})` : ''}">${!picOf(id) ? pose(YAW[id]) : ''}<span class="lbl">${S.upload.slots[id].name}</span></button>`).join('')}</div>
      <div class="g-body"><div class="g-title"><h1 class="h1">${G.readyTitle}</h1></div><p class="lead">${G.readyLead}</p>${noProfile() ? `<p class="g-why">${noProfile()}</p>` : ''}</div>
      <div class="g-actions">${step > 0 ? `<button type="button" class="btn btn-quiet g-back" data-g-step="${step - 1}">${BACK_ICON}${G.back}</button>` : ''}<button type="button" class="btn btn-primary" id="g-start" ${$('#start').disabled ? 'disabled' : ''}>${S.upload.start}${ARROW}</button>
        ${gMore ? '' : `<button type="button" class="btn" id="g-more">${PLUS}${G.more}</button>`}</div>
    </section>${gMore ? `<div class="g-more" id="g-more-box"></div>` : ''}`;
  } else {
    const id = STEPS[step], d = scene[id], bad = d.state === 'error', busy = isBusy(id), open = !isDone(id) || gRedo === id, live = !!cam && !camSheet && open && !busy;
    gCur = id;
    html = `<section class="g-card" data-slot="${id}">
      ${live ? '<div class="g-pose cam" id="g-finder-slot"></div>' : gPose(id)}
      <div class="g-body">
        <span class="kicker">${fill(G.step, { n: step + 1, total: STEPS.length })}${REQUIRED.includes(id) ? '' : ` · ${G.optional}`}</span>
        <div class="g-title"><h1 class="h1">${G.titles[id]}</h1>${helpHTML()}</div>
        <p class="lead">${live ? S.capture.guides[id] : S.upload.slots[id].hint}</p>
        ${REQUIRED.includes(id) || live ? '' : `<p class="g-why">${G.profileWhy}</p>`}
        ${live ? `<p class="g-hint" id="g-hint" aria-live="polite">${cam.hint}</p>` : ''}
        ${gCamErr && open && !live ? `<p class="g-msg">${G.camDenied}</p>` : ''}
        ${live ? '' : gManage(id)}
        ${!open || busy || live ? '' : `<p class="g-ask">${G.askCam}</p>`}
      </div>
      <div class="g-actions">${step > 0 ? `<button type="button" class="btn btn-quiet g-back" data-g-step="${step - 1}">${BACK_ICON}${G.back}</button>` : ''}${live && cam.shot
        ? `<button type="button" class="btn btn-primary" data-g-use>${CHECK}${S.capture.use}</button><button type="button" class="btn" data-g-retake>${CAM_ICON}${S.capture.retake}</button>`
        : live ? `<button type="button" class="btn btn-primary" data-g-shoot>${SHUTTER}${S.capture.shutter}</button><button type="button" class="btn" data-g-file>${FILE_ICON}${G.fromFolder}</button><button type="button" class="link" data-g-off>${G.camOff}</button>`
        : !open ? `<button type="button" class="btn btn-primary" data-g-step="${gNext()}">${G.next}${ARROW}</button><button type="button" class="btn" data-g-redo>${CAM_ICON}${S.upload.replace}</button>`
        : `<button type="button" class="btn btn-primary" data-g-cam ${busy ? 'disabled' : ''}>${CAM_ICON}${G.openCam}</button><button type="button" class="btn" data-g-file ${busy ? 'disabled' : ''}>${FILE_ICON}${G.fromFolder}</button>${gFrameOk(id) ? `<span class="g-vpair"><button type="button" class="btn" data-g-video ${busy ? 'disabled' : ''}>${FILM}${G.video}</button><button type="button" class="btn" data-act="frame" ${busy ? 'disabled' : ''} aria-label="${S.assist.fromVideo}">${G.frame}</button></span>`
          : `<button type="button" class="btn" data-g-video ${busy ? 'disabled' : ''}>${FILM}${G.video}</button>`}`}</div>
      ${open && !busy && !live && REQUIRED.includes(id) ? `<p class="small muted g-vhint">${G.videoHint}</p>` : ''}
      ${REQUIRED.includes(id) ? '' : `<div class="g-skiprow">${isDone(id) ? '' : `<button type="button" class="btn btn-quiet" data-g-skip>${G.skip}</button>`}<button type="button" class="btn g-go" id="g-start2" ${$('#start').disabled ? 'disabled' : ''}>${S.upload.start}${ARROW}</button></div>`}
    </section>`;
  }
  html += `<p class="g-alt"><button type="button" class="link" id="to-list">${G.oneByOne}</button></p>`;
  const camKey = html.includes('id="g-finder-slot"') ? (cam?.shot ? 'shot' : 'cam') : 'still';
  gSwap(`guide|${step}|${camKey}|${gMore}`, () => {
    gFrame();
    if (html !== gLast) { gLast = html; $('#g-main').innerHTML = html; }
    if (pills !== gPills) { gPills = pills; $('#g-steps').innerHTML = pills; }
    $('#guide').classList.toggle('wide', gMore && step === STEPS.length);
    glide();
    const slotEl = $('#g-finder-slot');
    if (cam && slotEl && cam.el.parentElement !== slotEl) { slotEl.append(cam.el); drawRing(); if (cam.video.paused && cam.stream) cam.video.play().catch(() => {}); }
    if (cam && !slotEl) { holdOff(); }
    if (gMore && step === STEPS.length && $('#extras-g').parentElement !== $('#g-more-box')) $('#g-more-box').append($('#extras-g'));
  });
}
// After the three, the two profiles as steps of their own (MC, 6 Dec): not required, but asked for plainly. Each has
// Atla, and Modeli oluştur stands there too; a skipped profile is not asked for again.
const gNext = () => { const i = REQUIRED.findIndex(id => !isDone(id)); if (i >= 0) return i;
  const j = STEPS.findIndex(id => !REQUIRED.includes(id) && !isDone(id) && !gSkip[id]); return j < 0 ? STEPS.length : j; };
// A video instead of photos (MC, 6 Dec): it goes in the video slot, its editor opens on "Kareleri otomatik bul", and the
// poses it finds fill the photo slots still empty; only what it cannot find is asked for.
function gVideo() {
  picker.accept = 'video/mp4,video/quicktime,.mov'; picker.onchange = () => { take('video', picker.files[0], { auto: true }); picker.value = ''; }; picker.click();
}
const gTake = (id, withCam) => withCam ? camOpen() : choose(id);
document.addEventListener('click', e => {
  if (!FLOW) return;
  const t = e.target.closest('button'); if (!t) return;
  const id = t.closest('[data-slot]')?.dataset.slot;
  if (t.dataset.gStep !== undefined) { gStep = +t.dataset.gStep; gAuto = false; gMore = false; gRedo = null; holdOff(); renderGuide(); }
  else if (t.hasAttribute('data-g-cam')) gTake(id, HAS_CAM);
  else if (t.hasAttribute('data-g-file')) gTake(id, false);
  else if (t.hasAttribute('data-g-video')) gVideo();
  else if (t.hasAttribute('data-g-redo')) { gRedo = id; gStep = STEPS.indexOf(id); gAuto = false; renderGuide(); }
  else if (t.hasAttribute('data-g-skip')) { gSkip[id] = true; gAuto = true; gRedo = null; renderGuide(); }
  else if (t.hasAttribute('data-g-shoot')) shoot();
  else if (t.hasAttribute('data-g-use')) useShot();
  else if (t.hasAttribute('data-g-retake')) retake();
  else if (t.hasAttribute('data-g-off')) camClose();
  else if (t.id === 'g-more') { gMore = true; renderGuide(); }
  else if (t.id === 'g-start' || t.id === 'g-start2') $('#start').click();
  else if (t.id === 'to-list') { if (cam) camClose(); gView = 'list'; renderGuide(); scrollTo(0, 0); }
  else if (t.id === 'to-guide') { gView = 'guide'; gAuto = true; renderGuide(); scrollTo(0, 0); }
}, sig);
function render() {
  if (!life.on) return;
  $('#steps').innerHTML = Object.entries(S.app.steps).map(([k, v], i) =>
    `<li ${k === 'photos' ? 'aria-current="step"' : ''}><span class="num">${i + 1}</span><span class="step-name">${v}</span></li>`).join('');
  $('#delete').textContent = S.app.deleteData;
  $('#delete').onclick = () => openDelete($('#delete'), ctx.wipe);   // in place, as in the app (sheets.js)
  $('#title').textContent = S.upload.title;
  $('#lead').textContent = S.upload.lead;
  $('#k-required').textContent = S.upload.required;

  $('#k-optional').textContent = S.upload.optional;
  $('#many').innerHTML = `<span class="ic">${STACK}</span><p>${S.upload.many.strip}</p><button class="btn btn-small" data-act="many">${S.upload.many.pick}</button>`;
  // The other way in, beside the three (MC, 6 Dec): YA DA, centred between the cards, then a dark video card.
  const orVideo = FLOW ? `<div class="or-sep" aria-hidden="true"><span>${S.upload.guided.or}</span></div>` + (scene.video.state !== 'empty' ? slot('video') : `
    <article class="slot add vcard">
      <button type="button" class="pose" data-g-video aria-label="${S.upload.guided.video}"><span class="plus">${FILM}</span></button>
      <div class="meta"><div class="name"><h3 class="h3">${S.upload.guided.video}</h3></div><p class="small muted" style="margin:0">${S.upload.guided.videoCard}</p>
        <div class="actions"><button class="btn btn-small btn-cam" data-g-video>${FILM}${S.upload.chooseVideo}</button></div></div></article>`) : '';
  $('#required').innerHTML = REQUIRED.map(id => slot(id)).join('') + orVideo;
  $('#optional').innerHTML = OPTIONAL.filter(id => !(FLOW && id === 'video')).map(id => slot(id, true)).join('') + extras.map(xslot).join('') + addTile();
  settle();
  renderExtras();
  $('#tips-title').textContent = S.upload.tipsTitle;
  $('#tips').innerHTML = S.upload.tips.map((t, i) => `<li style="--i:${i}"><span class="ic">${TIP[i] || TIP[0]}</span>${t}</li>`).join('');
  // Limits as chips, from GET /api/v1/limits: the types the picker accepts, then the caps.
  const L = S.upload.limits, chips = a => `<div class="chips">${a.map(([c, soft]) => `<span class="chip${soft ? ' soft' : ''}">${c}</span>`).join('')}</div>`;
  $('#limits').innerHTML = `<div class="row-l"><span>${L.photo}</span>${chips([['JPEG'], ['PNG'], ['HEIC'], [fill(L.maxSize, { max_mb: LIMITS.photo.max_bytes / 1048576 }), 1]])}</div>
    <div class="row-l"><span>${L.video}</span>${chips([['MP4'], ['MOV'], [fill(L.maxSize, { max_mb: LIMITS.video.max_bytes / 1048576 }), 1], [fill(L.maxLen, { max_s: LIMITS.video.max_seconds }), 1]])}</div>`;
  const missing = REQUIRED.filter(id => ['empty', 'tooLarge', 'failed', 'searching', 'noFrame', 'videoUnreadable'].includes(scene[id].state)).length;
  const errors = REQUIRED.filter(id => scene[id].state === 'error').length;
  const busy = REQUIRED.some(id => ['uploading', 'checking', 'working'].includes(scene[id].state));
  $('#state-main').textContent = missing ? fill(S.upload.missing, { done: REQUIRED.length - missing, total: REQUIRED.length }) : errors ? S.upload.fix : S.upload.ready;
  $('#start').textContent = S.upload.start;
  $('#start').disabled = !(capture?.ready) || busyAny() || starting;
  if (liveNote) $('#state-main').textContent = liveNote;
  if (FLOW) renderGuide();
}
render();
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
renderYaws(DEMO_GLB, [...new Set([0, 45, -45, 90, -90, -8, ...TURN, ...FRAMES])])
  .then(r => { if (!life.on) return; IMG = r; render(); example(); }).catch(e => console.warn('demo head not found, keeping the glyphs', e));

// Tips example: front, right, left, as the three photos; the frame breathes in CSS.
function example() {
  const seq = [0, 45, -45], a = $('#ex-a'), b = $('#ex-b'); let k = 0;
  a.src = IMG[0]; a.classList.add('on'); if (still) return;
  life.free.push(clearInterval.bind(null, setInterval(() => { k = (k + 1) % seq.length; const [on, off] = k % 2 ? [b, a] : [a, b]; on.src = IMG[seq[k]]; on.classList.add('on'); off.classList.remove('on'); }, 3200)));
}

// Manage menu: opens over its tile; Esc or a click outside closes it and gives focus back to the button.
function closeMenus(focus) {
  document.querySelectorAll('.menu:not([hidden])').forEach(m => { m.hidden = true; const b = document.querySelector(`[data-menu="${m.id.slice(5)}"]`); b?.setAttribute('aria-expanded', 'false'); if (focus) b?.focus(); });
}
document.addEventListener('click', e => {
  const b = e.target.closest('[data-menu]');
  if (b) { const m = $('#menu-' + b.dataset.menu), open = m.hidden; closeMenus(); m.hidden = !open; b.setAttribute('aria-expanded', open); if (open) m.querySelector('button').focus(); return; }
  if (!e.target.closest('.menu')) closeMenus();
  else if (e.target.closest('[role="menuitem"]')) closeMenus(true);
}, sig);
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeMenus(true);
  const m = e.target.closest?.('.menu'); if (!m || !['ArrowDown', 'ArrowUp'].includes(e.key)) return;
  const items = [...m.querySelectorAll('[role="menuitem"]')], i = items.indexOf(e.target);
  items[(i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length].focus(); e.preventDefault();
}, sig);

/* ---------- live prototype: the real capture behind the same tiles ---------- */
function derive() {
  for (const id of [...REQUIRED, ...OPTIONAL]) {
    if (local[id]) { scene[id] = { ...local[id], preview: local[id].preview || previews[id] }; continue; }
    const inp = capture?.inputs?.[id];
    if (!inp) { scene[id] = { state: 'empty' }; continue; }
    const ws = (capture.qc?.warnings || []).filter(w => w.view === id && w.code !== 'missing_photo');
    const err = ws.find(w => w.severity === 'error'), warn = ws.find(w => w.severity === 'warning'), info = ws.find(w => w.severity === 'info');
    scene[id] = { state: err ? 'error' : warn ? 'warning' : 'ok', message: (err || warn || info)?.message, type: TYPE[inp.type] || inp.type, bytes: inp.bytes, preview: previews[id], seconds: id === 'video' ? videoSec || undefined : undefined };
  }
  // Extras from the capture (docs/API.md "Extra photos"): QC's angle by extra_index, its warnings, then the uploads in flight.
  extras.length = 0;
  (capture?.extras || []).forEach((e, i) => {
    const qc = capture.qc?.photos?.find(p => p.view === 'extra' && p.extra_index === i);
    const ws = (capture.qc?.warnings || []).filter(w => w.extra_index === i);
    const state = ws.some(w => w.code === 'extra_duplicate') ? 'duplicate' : ws.some(w => w.code === 'extra_no_face') ? (qc?.face_found === false ? 'noFace' : 'noAngle')
      : qc?.yaw_deg != null ? 'ok' : 'noAngle';   // no angle in the answer (or no QC entry from this API build): say so, never wait forever
    extras.push({ state, pic: null, preview: xprev[e.id], yaw_deg: qc?.yaw_deg, pitch_deg: qc?.pitch_deg, id: e.id });
  });
  extras.push(...xpending);
}
const xpending = [], xprev = {};
async function sendExtra(file) {
  const heic = isHeic(file), p = { state: 'uploading', progress: 0, pic: null, preview: !heic && file.type.startsWith('image/') ? URL.createObjectURL(file) : null };
  if (heic) heicPreview(file).then(u => { p.preview = u; if (p.id) xprev[p.id] = u; redraw(); }).catch(e => console.warn('HEIC preview not decoded', e));
  xpending.push(p); redraw();
  try {
    await ensureCapture();
    const r = await postExtra(capture.id, file, f => { p.progress = f; if (f >= 1) p.state = 'checking'; redrawSoon(); });
    keep(r.capture); p.id = r.id; if (p.preview) xprev[r.id] = p.preview; liveNote = '';
  } catch (e) { if (!(e.status === 404 && await extraGone())) liveNote = e.message; }
  xpending.splice(xpending.indexOf(p), 1); redraw();
}
async function removeExtra(i) {
  const x = extras[i]; if (!x?.id || !capture) return;
  try { keep(await serial(() => api.removeExtra(capture.id, x.id))); delete xprev[x.id]; liveNote = ''; } catch (e) { if (!(e.status === 404 && await extraGone())) liveNote = e.message; }
  redraw();
}
const redraw = () => { derive(); render(); };
let drawT = 0; const redrawSoon = () => { if (!drawT) drawT = requestAnimationFrame(() => { drawT = 0; redraw(); }); };
// One capture for uploads that start together (several extras at once): they share the same POST.
let capP = null;
async function ensureCapture() {
  if (capture) return capture;
  capP ??= api.createCapture().then(c => { if (!life.on) { void api.deleteCapture(c.id).catch(() => {}); throw new Error('closed'); } keep(c); return c; }).finally(() => { capP = null; });
  return capP;
}
// HEIC: Chrome and Firefox cannot show it in an <img>, so its preview is decoded in the browser (the app's heic.ts).
const sendTok = {};
const heicPreview = async file => URL.createObjectURL(await decodeHeic(file));
async function send(id, file) {
  const heic = isHeic(file), tok = sendTok[id] = {};
  local[id] = { state: 'uploading', progress: 0, type: TYPE[file.type] || (heic ? 'HEIC' : ''), bytes: file.size, preview: file.type.startsWith('image/') && !heic ? URL.createObjectURL(file) : previews[id] };
  if (heic) heicPreview(file).then(u => { if (sendTok[id] !== tok) return; previews[id] = u; if (local[id]) local[id].preview = u; redraw(); })
    .catch(e => console.warn('HEIC preview not decoded', e));
  redraw();
  try {
    await ensureCapture();
    keep(await putInput(capture.id, id, file, f => { local[id].progress = f; if (f >= 1) local[id].state = 'checking'; redrawSoon(); }));
    if (local[id].preview) previews[id] = local[id].preview; delete local[id]; liveNote = '';
  } catch (e) {
    if (!life.on) return;
    if (e.status === 404) return ctx.gone();
    if (e.code === 'network' || e.code === 'queue_full') return ctx.paused(e.code === 'network' ? 'offline' : 'queueFull', { [id]: file });
    local[id] = { state: 'error', message: e.message, type: local[id].type, bytes: 0, preview: local[id].preview };
  }
  redraw();
}
const videoSeconds = file => readSeconds(file).then(s => s || 0);
async function take(id, file, opts = {}) {
  if (!file) return;
  const video = id === 'video', lim = video ? LIMITS.video : LIMITS.photo;
  if (video) {
    const sec = await videoSeconds(file);
    if (!sec) { local[id] = { state: 'error', message: S.assist.videoUnreadable, bytes: file.size, type: TYPE[file.type] }; return redraw(); }
    posterOf(file).then(u => { if (u) { previews.video = u; if (local.video) local.video.preview = u; redraw(); } });
    if (sec > lim.max_seconds + .5) { local[id] = { state: 'tooLong', seconds: Math.round(sec), bytes: file.size, type: TYPE[file.type], file }; redraw(); return openVideoEditor(opts); }
    if (file.size > lim.max_bytes) { local[id] = { state: 'tooBig', seconds: Math.round(sec), bytes: file.size, type: TYPE[file.type], file }; return redraw(); }
    videoSec = Math.round(sec);
  }
  if (file.size > lim.max_bytes) { local[id] = { state: 'tooLarge', bytes: file.size, seconds: 0, type: TYPE[file.type], file }; return redraw(); }
  if (video) videoFile = file;
  send(id, file);
  if (video) openVideoEditor(opts);   // a video just chosen opens its editor (MC, 6 Dec: "yükledim, bir şey olmadı")
}
// The live video (MC, 6 Dec: "videoda mocku kaldır"): the file stays in this tab for the frame search; its first
// frame is the tile's picture. Nothing of it leaves the tab except the upload itself.
async function posterOf(file) {
  const v = document.createElement('video'); v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = URL.createObjectURL(file);
  try {
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = rej; });
    v.currentTime = Math.min(.5, v.duration / 2); await new Promise(r => { v.onseeked = r; });
    const c = document.createElement('canvas'), k = 480 / Math.max(v.videoWidth, v.videoHeight); c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k);
    c.getContext('2d').drawImage(v, 0, 0, c.width, c.height); return c.toDataURL('image/jpeg', .8);
  } catch { return null; } finally { URL.revokeObjectURL(v.src); }
}
// Shrink: redraw the photo at a smaller size as JPEG until it fits (HEIC cannot be read by the browser).
async function shrink(id) {
  const f = local[id]?.file; if (!f) return;
  try {
    send(id, await compressPhoto(f, LIMITS.photo.max_bytes));
  } catch { local[id] = { state: 'error', message: 'Bu fotoğraf küçültülemedi. JPEG ya da PNG seçin.', bytes: 0 }; redraw(); }
}
// Clip (too long) or compress (short but too big): the video is played once in the tab and recorded again, the first
// max_seconds of it, at a bitrate that fits the size limit. The tile counts the seconds; the tab must stay open.
async function reRecord(id, mode, from = 0, to = null) {
  const d = local[id], f = d?.file; if (!f) return;
  if (!canClip()) { local[id] = { ...d, state: 'failed', why: mode === 'clip' ? 'noClip' : 'compress' }; return redraw(); }
  const total = to !== null ? Math.min(to - from, LIMITS.video.max_seconds) : Math.min(d.seconds || LIMITS.video.max_seconds, LIMITS.video.max_seconds);
  local[id] = { ...d, state: 'working', mode, done: 0, total }; redraw();
  try {
    // media.ts clipVideo: played once in the tab and recorded again at a bitrate that fits the size limit
    const secs = to !== null ? total : videoFix(d.seconds || 0, LIMITS.video.max_seconds).seconds;
    const out = await clipVideo(f, secs, LIMITS.video.max_bytes, s => { if (local[id]) { local[id].done = Math.min(total, Math.floor(s)); redrawSoon(); } }, from);
    if (!life.on) return;
    videoFile = out; videoSec = Math.round(total); send(id, out);
  } catch { if (!life.on) return; local[id] = { ...d, state: 'failed', why: mode === 'clip' ? 'clip' : 'compress' }; redraw(); }
}
const clip = id => reRecord(id, 'clip'), compress = id => reRecord(id, 'compress');
async function removeInput(id) {
  delete local[id]; delete previews[id];
  if (capture?.inputs?.[id]) { try { keep(await serial(() => api.removeInput(capture.id, id))); liveNote = ''; } catch (e) { if (e.status === 404) return ctx.gone(); liveNote = e.message; } }
  redraw();
}
const picker = Object.assign(document.createElement('input'), { type: 'file', hidden: true }); add(picker);
function choose(id) {
  picker.accept = id === 'video' ? 'video/mp4,video/quicktime,.mov' : 'image/jpeg,image/png,image/heic,.heic';
  picker.onchange = () => { take(id, picker.files[0]); picker.value = ''; }; picker.click();
}
{   // the capture main.ts read (resume.ts)
  redraw();
  gBoot = true; if (FLOW) renderGuide();
  document.addEventListener('click', e => {
    const b = e.target.closest('[data-act]'), id = b?.closest('[data-slot]')?.dataset.slot; if (!b || !id) return;
    ({ choose, remove: i => { if (i === 'video') { videoFile = null; videoSec = 0; } removeInput(i); }, shrink, clip, compress, drop: i => { delete local[i]; redraw(); } })[b.dataset.act]?.(id);
  }, sig);
  $('#start').onclick = async () => {
    $('#start').disabled = true; starting = true;
    const r = await startOutcome(capture.id, api);   // start.ts: a 409 job_active follows the running job
    starting = false; if (!life.on) return;
    if (r.kind === 'job') return ctx.startJob(r.job);
    if (r.kind === 'gone') return ctx.gone();
    if (r.kind === 'full') return ctx.queueFull();
    liveNote = r.message; redraw();
  };
  $('#delete').onclick = () => openDelete($('#delete'), ctx.wipe);   // in place, as in the app (sheets.js)
}

/* ---------- "Fotoğraf çek" from a tile: the same camera as the step card ---------- */
// MC, 6 Dec: the tiles' Çek opened the old capture screen; now it is the step card's camera (ring, sweep, automatic shot
// after a calm 1.5 s, flash and click) in a panel over the tiles, for that one slot or for an extra photo. The finder
// element is the same one; while this panel is open the step card does not show it.
let camSheet = null;
const camId = () => camSheet ? camSheet.id : gCur;
async function openCamSheet(id) {
  if (cam) camClose();
  const name = id === 'extra' ? X.add : S.upload.slots[id].name;
  const el = sheet('camera', `<div class="head"><h2 class="h2" style="margin:0">${name}</h2><p class="small muted" style="margin:0">${S.capture.guides[id] || ''}</p></div>
    <div class="g-pose cam cs-finder"></div><p class="g-hint" id="g-hint" aria-live="polite"></p><div class="foot" id="cs-foot"></div>`);
  camSheet = { id, el };
  const mo = new MutationObserver(() => { if (!el.isConnected) { mo.disconnect(); if (camSheet?.el === el) { camSheet = null; camClose(); } } });
  mo.observe(document.body, { childList: true });
  const p = camOpen(); if (cam) el.querySelector('.cs-finder').append(cam.el); csFoot();
  await p;
  if (camSheet?.el === el && !cam) { el.querySelector('#g-hint').textContent = G.camDenied; csFoot(); }
}
function csFoot() {
  const f = camSheet?.el.querySelector('#cs-foot'); if (!f) return;
  f.innerHTML = cam?.shot ? `<button type="button" class="btn" data-cs="retake">${CAM_ICON}${S.capture.retake}</button><button type="button" class="btn btn-primary" data-cs="use">${CHECK}${S.capture.use}</button>`
    : `<button type="button" class="btn" data-close>${S.app.cancel}</button><button type="button" class="btn" data-cs="file">${FILE_ICON}${G.fromFolder}</button>`
      + (cam ? `<button type="button" class="btn btn-primary" data-cs="shoot">${SHUTTER}${S.capture.shutter}</button>` : '');
}
document.addEventListener('click', e => {
  const b = e.target.closest('[data-act="camera"]'); if (b) return openCamSheet(b.closest('[data-slot]').dataset.slot);
  const c = e.target.closest('[data-cs]'); if (!c || !camSheet) return;
  const k = c.dataset.cs, { id, el } = camSheet;
  if (k === 'shoot') shoot();
  if (k === 'retake') retake();
  if (k === 'use') useShot();
  if (k === 'file') { closeSheet(el, { remove: true }); id === 'extra' ? xpicker.click() : choose(id); }
}, sig);

/* ---------- several photos at once: placement by head angle ---------- */
// Mock of what the browser's own check finds (face, head angle in degrees, sharpness); the server QC stays the judge.
// Angles as the QC writes them: plus or minus, 0 = front. Nothing uploads before "Yerleştir ve yükle".
let DROP = [];
const PHOTO_SLOTS = ['front', 'right45', 'left45', 'right90', 'left90'];
const sheet = (cls, html) => { document.querySelectorAll('.scrim.pick').forEach(x => x.remove());   // one at a time
  const el = document.createElement('div'); el.className = 'scrim pick ' + cls; el.innerHTML = `<div class="sheet" role="dialog" aria-modal="true">${html}</div>`; add(el);
  const close = () => closeSheet(el, { remove: true }); el.addEventListener('click', e => { if (e.target === el || e.target.closest('[data-close]')) close(); });
  addEventListener('keydown', function k(e) { if (e.key === 'Escape') { close(); removeEventListener('keydown', k); } }, sig); return el; };
// A photo not read yet is a silhouette that breathes (MC, 6 Dec: not a blank box), then its own picture.
const thumb = (yaw, wait, url) => url && !wait ? `<span class="th" style="background-image:url(${url})"></span>`   // the photo itself (live)
  : `<span class="th${wait ? ' wait' : ''}">${wait ? pose(0) : yaw === null ? PICT : pose(yaw)}</span>`;   // flat, never the 3D head (MC, 6 Dec)
// Live: several real photos. Each is read in this browser (vision.js: the app's MediaPipe check), then placed as the
// app does (analysis/drop.ts): the sharpest photo wins a free slot by its head angle; a photo no slot takes becomes
// an extra (row 25); a duplicate, a non-photo, an unreadable one or one with no face is listed as not placed.
const manyPicker = Object.assign(document.createElement('input'), { type: 'file', multiple: true, hidden: true, accept: 'image/jpeg,image/png,image/heic,.heic,.heif' });
add(manyPicker);
manyPicker.onchange = () => { const f = [...manyPicker.files]; manyPicker.value = ''; if (f.length) bulk(f); };
async function bulk(files) {
  const V = await vision();
  DROP = files.map(f => ({ name: f.name, file: f, yaw: null, wait: true, url: null }));
  let r = openPlacement(true);
  const seen = new Set(), best = new Map();
  for (const [i, x] of DROP.entries()) {
    const f = x.file, photo = /^image\//.test(f.type) || isHeic(f), key = `${f.name}|${f.size}|${f.lastModified}`;
    let blob = f;
    if (photo && isHeic(f)) { try { x.url = await heicPreview(f); blob = await (await fetch(x.url)).blob(); } catch { blob = null; } }
    else if (photo) x.url = URL.createObjectURL(f);
    const a = !photo || !blob || seen.has(key) ? null : await V.analyze(blob);
    if (seen.has(key)) x.reason = 'duplicate'; else if (!photo) x.reason = 'notPhoto'; else if (!a) x.reason = 'unreadable'; else if (!a.faceCount) x.reason = 'noFace';
    seen.add(key);
    if (a?.faceCount) {
      x.deg = Math.round(a.yaw); x.sharp = a.sharpness;
      const free = a.slot && ['empty'].includes(scene[a.slot]?.state), held = a.slot && best.get(a.slot);
      if (free && (!held || held.sharp < a.sharpness)) { if (held) { delete held.slot; held.extra = true; } best.set(a.slot, x); x.slot = a.slot; }
      else x.extra = true;   // no free slot fits it: an extra photo, measured by the QC (row 25)
    }
    x.wait = false;
    readRow(r, i);
  }
  placeDone(r);
}
// One row of the placement box: a silhouette while it waits, then its picture and where it goes; the choice once all are read.
const placeTxt = x => { const M = S.upload.many;
  return x.wait ? `<span>${x.name}</span>` : `<b>${x.reason ? M.reason[x.reason] : x.extra ? `${X.asExtra} · ${ang(x.deg)}` : S.upload.slots[x.slot].name + ` · ${Math.abs(x.deg)}°`}</b><span>${x.name}</span>`; };
const placeRow = (x, reading) => `<div class="item${x.wait ? ' waiting' : x.reason ? ' skip' : ''}">${thumb(x.yaw, x.wait, x.url)}
    <span class="txt">${placeTxt(x)}</span>
    ${reading || x.reason ? '' : `<select aria-label="${x.name}">${PHOTO_SLOTS.map(s2 => `<option value="${s2}" ${s2 === x.slot ? 'selected' : ''}>${S.upload.slots[s2].name}</option>`).join('')}<option value="extra" ${x.extra ? 'selected' : ''}>${X.asExtra}</option><option value="">${S.upload.many.skip}</option></select>`}</div>`;
// A photo just read: its row changes in place (the picture eases in), and the count moves on. A sharper photo may take
// a slot from one read before, so the words of the rows already read follow too.
function readRow(r, i) {
  const items = r.querySelectorAll('.place .item'), it = items[i], x = DROP[i];
  if (it) { it.querySelector('.th').outerHTML = thumb(x.yaw, false, x.url); it.classList.remove('waiting'); it.classList.toggle('skip', !!x.reason); it.classList.add('read'); }
  DROP.forEach((y, j) => { const t = items[j]?.querySelector('.txt'), h = placeTxt(y); if (t && t.innerHTML !== h) t.innerHTML = h; });
  r.querySelector('.head p').textContent = `${DROP.filter(y => !y.wait).length} / ${DROP.length}`;
}
// All read: the same box becomes the placement (MC, 6 Dec: no second box popping up), its rows easing in.
function placeDone(r) { if (!r.isConnected) return; fillPlacement(r, false); r.querySelector('.place').classList.add('settle'); }
function openPlacement(reading) { const el = sheet('placement', ''); fillPlacement(el, reading); return el; }
function fillPlacement(el, reading) {
  const M = S.upload.many, done = DROP.filter(x => !x.wait).length;
  const placed = DROP.filter(x => x.slot || x.extra), skipped = DROP.filter(x => x.reason);
  el.querySelector('.sheet').innerHTML = `<div class="head"><h2 class="h2" style="margin:0">${reading ? M.reading : fill(M.title, { n: DROP.length })}</h2>
      <p class="small muted" style="margin:0">${reading ? `${done} / ${DROP.length}` : M.lead}</p></div>
    <div class="place">${reading ? DROP.map(x => placeRow(x, true)).join('') : placed.map(x => placeRow(x)).join('') + (skipped.length ? `<h3 class="kicker">${M.skippedTitle}</h3>` + skipped.map(x => placeRow(x)).join('') : '')}</div>
    <div class="foot"><button class="btn" data-close>${S.app.cancel}</button><button class="btn btn-primary" id="place-go" ${reading ? 'disabled' : ''}>${M.confirm} (${placed.length})</button></div>`;
  // One photo per place (QA, 6 Dec): choosing a place another photo has swaps the two, so no photo is ever lost.
  const sels = [...el.querySelectorAll('select')];
  sels.forEach(s2 => { s2.dataset.was = s2.value; s2.addEventListener('change', () => {
    const other = s2.value && s2.value !== 'extra' && sels.find(o => o !== s2 && o.value === s2.value);
    if (other) { other.value = s2.dataset.was; other.dataset.was = other.value; }
    s2.dataset.was = s2.value; }); });
  el.querySelector('#place-go').onclick = () => {   // the draft: the tiles fill; the app uploads each file to its slot
    // each real file goes to the place chosen in its row
    const used = new Set(); el.querySelectorAll('select').forEach((sel, i) => { const f = placed[i].file; if (!f || !sel.value) return; if (sel.value === 'extra' || used.has(sel.value)) return sendExtra(f); used.add(sel.value); take(sel.value, f); });   // a place twice: the second photo goes in as an extra, never lost
    closeSheet(el, { remove: true });
  };
  return el;
}



/* ---------- the video editor (MC, 6 Dec): opens as soon as a video is chosen, and from its tile ----------
   Trim: a strip of the video's own frames with a white frame round the kept part; its handles and the frame itself drag,
   a tap elsewhere moves the play head. Kareleri otomatik bul: frames across the kept part are read here (vision.js),
   and each pose gets its nearest one, ticked when its slot is still empty. Kareden elle seç: the frame under the play
   head goes to the slot picked. In the mock the "video" is the silhouettes turning right to left. */
const VE = S.upload.videoEdit, SLOTS5 = ['front', 'right45', 'left45', 'right90', 'left90'];
const mmss = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
const PLAY = '<svg viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><path d="M3.5 2.2v9.6L11.5 7z"/></svg>';
const PAUSE = '<svg viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><rect x="3" y="2.5" width="3" height="9" rx="1"/><rect x="8" y="2.5" width="3" height="9" rx="1"/></svg>';
async function grabFrames(file, times, size, each) {
  const v = document.createElement('video'); v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = URL.createObjectURL(file);
  try {
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = rej; });
    const out = [];
    for (const t of times) {
      v.currentTime = Math.min(t, v.duration - .05); await new Promise(r => { v.onseeked = r; });
      const k = size ? size / Math.max(v.videoWidth, v.videoHeight) : 1, c = document.createElement('canvas');
      c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k); c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      out.push({ t, c }); await each?.(out.length, c, t);
    }
    return out;
  } finally { URL.revokeObjectURL(v.src); }
}
const TOL = { front: 8, right45: 10, left45: 10, right90: 18, left90: 18 };
async function openVideoEditor(opts = {}) {
  const file = local.video?.file || videoFile;
  if (!file) return;
  const max = LIMITS.video.max_seconds;
  let dur = 0, a = 0, b = 0, now = 0, tab = 'frames', playing = 0, url = null, auto = null, note = '';
  const el = sheet('video-edit', `<div class="head"><h2 class="h2" style="margin:0">${VE.title}</h2><p class="small muted" style="margin:0">${VE.lead}</p></div>
    <div class="ve-view"><video playsinline muted preload="auto" aria-label="${S.upload.slots.video.name}"></video><span class="chip ve-t"></span><span class="ve-pp" aria-hidden="true"></span></div>
    <div class="ve-time"><div class="ve-strip"><div class="ve-thumbs"></div><div class="ve-sel"><i class="h l" data-h="a"></i><i class="h r" data-h="b"></i></div></div>
      <div class="ve-meta"><button type="button" class="btn btn-small ve-play"></button><span class="ve-range"></span><button type="button" class="btn btn-small btn-primary" data-ve="trim" hidden>${VE.trimDo}</button><span class="tiny ve-limit"></span></div></div>
    <div class="ve-pane"></div>
    <div class="foot"><button class="btn" data-close>${VE.close}</button></div>`);
  const $e = q => el.querySelector(q), vid = $e('video'), strip = $e('.ve-strip');
  const stop = () => { clearInterval(playing); playing = 0; vid?.pause(); draw(); };
  const mo = new MutationObserver(() => { if (!el.isConnected) { mo.disconnect(); stop(); if (url) URL.revokeObjectURL(url); } }); mo.observe(document.body, { childList: true });
  {
    url = URL.createObjectURL(file); vid.src = url;
    await new Promise(r => { vid.onloadedmetadata = r; vid.onerror = r; });
    dur = vid.duration || 1;
  }
  b = Math.min(dur, max);
  // The strip: twelve of the video's own frames (silhouettes in the mock).
  const n = 12, times = Array.from({ length: n }, (_, i) => dur * (i + .5) / n);
  $e('.ve-thumbs').innerHTML = times.map(t => `<span></span>`).join('');
  grabFrames(file, times, 200, (i, c) => { const sp = $e(`.ve-thumbs span:nth-child(${i})`); if (sp) sp.style.backgroundImage = `url(${c.toDataURL('image/jpeg', .7)})`; }).catch(() => {});
  function seek(t) { now = Math.max(0, Math.min(dur, t)); if (vid) vid.currentTime = now; draw(); }
  function draw() {
    const over = b - a > max + .01;
    Object.assign($e('.ve-sel').style, { left: a / dur * 100 + '%', width: (b - a) / dur * 100 + '%' });
    $e('.ve-sel').classList.toggle('over', over);
    $e('.ve-range').textContent = fill(VE.range, { a: mmss(a), b: mmss(b), n: Math.round(b - a) });
    const lim = $e('.ve-limit'); lim.textContent = over ? fill(VE.over, { n: Math.round(b - a), max }) : fill(VE.limit, { max }); lim.classList.toggle('over', over); lim.classList.toggle('muted', !over);
    $e('.ve-t').textContent = mmss(now);
    $e('.ve-play').innerHTML = (playing ? PAUSE + VE.pause : PLAY + VE.play);
    const go = $e('[data-ve="trim"]'); go.hidden = !(a > .05 || b < dur - .05 || over); go.disabled = over;   // only once the strip is cut
  }
  // Drag: a handle moves its end (never longer than the limit, never under a second), the frame moves both; a tap seeks.
  strip.addEventListener('pointerdown', e => {
    const r = strip.getBoundingClientRect(), at = x => (x - r.left) / r.width * dur, h = e.target.dataset?.h, inSel = e.target.closest('.ve-sel');
    const t0 = at(e.clientX), a0 = a, b0 = b; stop(); strip.setPointerCapture(e.pointerId);
    const move = ev => {
      const t = Math.max(0, Math.min(dur, at(ev.clientX)));
      if (h === 'a') { a = Math.max(0, Math.min(t, b - 1)); if (b - a > max) a = b - max; seek(a); }
      else if (h === 'b') { b = Math.min(dur, Math.max(t, a + 1)); if (b - a > max) b = a + max; seek(b); }
      else if (inSel) { const d = Math.max(-a0, Math.min(dur - b0, t - t0)); a = a0 + d; b = b0 + d; seek(a); }
      else seek(t);
    };
    move(e); strip.addEventListener('pointermove', move);
    strip.addEventListener('pointerup', () => strip.removeEventListener('pointermove', move), { once: true });
  });
  // A click on the picture plays or pauses too; a big icon pops in its middle and fades (MC, 6 Dec).
  $e('.ve-view').addEventListener('click', e => { if (e.target.closest('.chip')) return; const was = !!playing; $e('.ve-play').click();
    const pp = $e('.ve-pp'); pp.innerHTML = was ? PAUSE : PLAY; pp.classList.remove('go'); void pp.offsetWidth; pp.classList.add('go'); });
  $e('.ve-play').onclick = () => {
    if (playing) return stop();
    if (now < a || now >= b - .05) seek(a);
    if (vid) vid.play().catch(() => {});
    const t0 = performance.now(), n0 = now;
    playing = setInterval(() => { const t = vid ? vid.currentTime : n0 + (performance.now() - t0) / 1000; now = t; if (now >= b) { now = b; stop(); } draw(); }, 50);
    draw();
  };
  // Two tabs (MC, 6 Dec): Kırp, and Kareler. Kareler is our pick for each pose, ticked by default (unless the slot has
  // a photo already); a tap unticks it, "Bu anı koy" puts the moment under the play head in its place.
  const thumbUrl = c => { const t = document.createElement('canvas'), k = 240 / Math.max(c.width, c.height); t.width = c.width * k; t.height = c.height * k; t.getContext('2d').drawImage(c, 0, 0, t.width, t.height); return t.toDataURL('image/jpeg', .7); };
  const on = {};
  const picked = () => SLOTS5.filter(id => on[id] && auto?.best[id]);
  function card(id) {
    const f = auto?.best[id], wait = !auto?.done, name = S.upload.slots[id].name;
    const an = wait ? '' : f ? [f.deg != null ? fill(VE.angle, { deg: f.deg }) : '', mmss(f.t), f.hand ? VE.byHand : ''].filter(Boolean).join(' · ') : isDone(id) ? VE.hasPhoto : VE.autoNone;
    return `<div class="ve-card${f || wait ? '' : ' none'}${wait ? ' wait' : ''}">
      <label class="th" style="${f?.url ? `background-image:url(${f.url})` : ''}">${f?.url ? '' : pose(f?.py ?? YAW[id])}${f ? `<input type="checkbox" data-pick="${id}" ${on[id] ? 'checked' : ''} aria-label="${name}">` : ''}</label>
      <span class="nm">${name}</span><span class="an">${an}</span>
      ${wait ? '' : `<button type="button" class="link ve-now" data-now="${id}">${VE.putNow}</button>`}</div>`;
  }
  const useLabel = () => { const n = picked().length; return VE.autoUse + (n ? ` (${n})` : ''); };
  function pane() {
    const P = $e('.ve-pane');
    if (tab === 'frames') {
      if (!auto) { run(); return; }
      const bar = P.querySelector('.bar i');
      if (!auto.done && bar) { bar.style.width = auto.read / auto.total * 100 + '%'; P.querySelector('.ve-read').textContent = fill(VE.autoReading, { n: auto.read, total: auto.total }); return draw(); }
      const miss = auto.done ? REQUIRED.filter(id => !auto.best[id] && !isDone(id)) : [];
      P.innerHTML = `<p class="small muted ve-read">${auto.done ? VE.framesHint : fill(VE.autoReading, { n: auto.read, total: auto.total })}</p>
        ${auto.done ? '' : `<div class="bar"><i style="width:${auto.read / auto.total * 100}%"></i></div>`}
        <div class="ve-res">${SLOTS5.map(card).join('')}</div>
        ${miss.length ? `<p class="ve-note">${fill(VE.autoMissing, { list: miss.map(id => S.upload.slots[id].name).join(', ') })}</p>` : ''}
        ${auto.done ? `<div class="row"><button type="button" class="btn btn-primary" data-ve="use" ${picked().length ? '' : 'disabled'}>${useLabel()}</button>
          <button type="button" class="btn" data-now="extra">${VE.extraNow}</button><button type="button" class="link" data-ve="run">${VE.rerun}</button></div>` : ''}
        ${note ? `<p class="ve-note">${note}</p>` : ''}`;
    }
    draw();
  }
  const frameFile = async (id, c) => new File([await new Promise(r => c.toBlob(r, 'image/jpeg', .92))], `${id}-kare.jpg`, { type: 'image/jpeg' });
  const nowCanvas = () => { const c = document.createElement('canvas'); c.width = vid.videoWidth; c.height = vid.videoHeight; c.getContext('2d').drawImage(vid, 0, 0); return c; };
  // The search: 24 frames across the kept part, read here (vision.js); each pose gets the frame nearest its angle,
  // within a few degrees (sharper wins a tie), ticked when its slot is still empty.
  async function run() {
    if (auto && !auto.done) return;
    stop(); const k = 24, ts = Array.from({ length: k }, (_, i) => a + (b - a) * (i + .5) / k);
    auto = { read: 0, total: k, frames: [], done: false, best: {} }; note = ''; pane();
    {
      visionP ??= vision().catch(() => null); const V = await visionP;
      await grabFrames(file, ts, 1280, async (i, c, t) => { if (!el.isConnected) throw 0; const r = V ? await V.analyze(c) : null; auto.frames.push({ t, c, yaw: r?.faceCount ? r.yaw : null, sharp: r?.sharpness || 0 }); auto.read = i; pane(); }).catch(() => {});
    }
    for (const id of SLOTS5) {
      const want = MEASURED_ALL[id], c = auto.frames.filter(f => f.yaw !== null && Math.abs(f.yaw - want) <= TOL[id]);
      const f = c.sort((p, q) => Math.abs(p.yaw - want) - Math.abs(q.yaw - want) || q.sharp - p.sharp)[0];
      if (f) auto.best[id] = { ...f, deg: shownDeg(f.yaw, id), url: f.c ? thumbUrl(f.c) : null };
      on[id] = !!f && !isDone(id);
    }
    auto.done = true; pane();
  }
  // A tick follows its frame: the video goes to that moment.
  $e('.ve-pane').addEventListener('change', e => { const i = e.target.closest('[data-pick]'); if (!i) return;
    on[i.dataset.pick] = i.checked; if (i.checked) seek(auto.best[i.dataset.pick].t);
    const u = $e('[data-ve="use"]'); if (u) { u.textContent = useLabel(); u.disabled = !picked().length; } });
  el.addEventListener('click', async e => {
    const x = e.target.closest('.ve-pane button, [data-ve="trim"]'); if (!x) return;
    if (x.dataset.ve === 'trim') {
      stop(); closeSheet(el, { remove: true });
      local.video = { state: 'working', mode: 'clip', file, seconds: Math.round(dur), bytes: file.size, type: TYPE[file.type] }; reRecord('video', 'clip', a, b);
    }
    if (x.dataset.ve === 'run') run();
    if (x.dataset.ve === 'use') {
      const ids = picked(); closeSheet(el, { remove: true }); gAuto = true;
      for (const id of ids) take(id, await frameFile(id, auto.best[id].c));
    }
    if (x.dataset.now === 'extra') {
      stop();
      sendExtra(await frameFile('extra', nowCanvas()));
      note = fill(VE.added, { slot: VE.extra }); pane();
    } else if (x.dataset.now) {   // this moment for that pose, ticked
      stop(); const id = x.dataset.now, f = { t: now, hand: true, yaw: null };
      { f.c = nowCanvas(); f.url = thumbUrl(f.c); visionP ??= vision().catch(() => null); const V = await visionP, r = V ? await V.analyze(f.c) : null; if (r?.faceCount) f.yaw = r.yaw; }
      if (f.yaw !== null) f.deg = shownDeg(f.yaw, id);
      auto.best[id] = f; on[id] = true; note = ''; pane();
    }
  });
  pane(); seek(0);
}

/* ---------- live: a frame from the real video for a photo slot ----------
   Twelve frames across the video are read in this tab (vision.js, the app's own check); the one whose head angle is
   nearest the slot's opens in the sheet, the others along the strip. "Bu kareyi kullan" uploads that frame as the
   slot's photo; the video itself stays as it is. */
const MEASURED_ALL = { front: 0, right45: -39, left45: 39, right90: -70, left90: 70 };   // pose.ts MEASURED_YAW
const shownDeg = (yaw, id) => Math.round(Math.abs(yaw) * (Math.abs(YAW[id]) && Math.abs(MEASURED_ALL[id]) ? Math.abs(YAW[id]) / Math.abs(MEASURED_ALL[id]) : 1));
async function liveSearch(id) {
  if (!videoFile) return;
  const n = FRAMES.length, out = [];
  local[id] = { state: 'searching', read: 0 }; redraw();
  const v = document.createElement('video'); v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = URL.createObjectURL(videoFile);
  try {
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = rej; });
    visionP ??= vision().catch(() => null); const V = await visionP;
    for (let i = 0; i < n; i++) {
      v.currentTime = v.duration * (i + .5) / n; await new Promise(r => { v.onseeked = r; });
      const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext('2d').drawImage(v, 0, 0);
      const a = V ? await V.analyze(c) : null;
      const t = document.createElement('canvas'), k = 240 / Math.max(c.width, c.height); t.width = Math.round(c.width * k); t.height = Math.round(c.height * k); t.getContext('2d').drawImage(c, 0, 0, t.width, t.height);
      out.push({ at: v.currentTime, full: c, thumb: t.toDataURL('image/jpeg', .7), yaw: a?.faceCount ? a.yaw : null, sharp: a?.sharpness || 0 });
      local[id] = { state: 'searching', read: i + 1 }; redraw();
    }
  } catch { local[id] = { state: 'videoUnreadable' }; URL.revokeObjectURL(v.src); return redraw(); }
  URL.revokeObjectURL(v.src);
  const read = out.filter(f => f.yaw !== null);
  if (!read.length) { local[id] = { state: 'noFrame' }; return redraw(); }
  const target = MEASURED_ALL[id], best = read.reduce((b, f) => (Math.abs(f.yaw - target) < Math.abs(b.yaw - target) ? f : b));
  delete local[id]; redraw();
  openFrameLive(id, out, best);
}
function openFrameLive(id, frames, best) {
  const A = S.assist, name = S.upload.slots[id].name; let pick = best;
  const el = sheet('frame', `<div class="head"><h2 class="h2" style="margin:0">${fill(A.fromVideoTitle, { slot: name })}</h2>
      <p class="small muted" style="margin:0">${fill(A.fromVideoLead, { slot: name.toLocaleLowerCase('tr') })}</p></div>
    <div class="frames"><div class="big"><img id="fr-img" alt=""><span class="chip" id="fr-angle"></span></div>
      <div class="strip">${frames.map((f, i) => `<button type="button" data-i="${i}" class="${f === best ? 'near' : ''}" aria-label="${f.at.toFixed(1)} sn" style="background-image:url(${f.thumb})"></button>`).join('')}</div>
      <div class="legend"><span>0:00</span><span>● ${A.nearest}</span><span>0:${String(Math.round(frames.at(-1).at)).padStart(2, '0')}</span></div></div>
    <div class="foot"><span class="note">${A.videoStays}</span><button class="btn" data-close>${S.app.cancel}</button><button class="btn btn-primary" id="fr-go">${A.useFrame}</button></div>`);
  const show = () => { el.querySelector('#fr-img').src = pick.full.toDataURL('image/jpeg', .85);
    el.querySelector('#fr-angle').textContent = pick.yaw === null ? A.noFace || '' : fill(A.frameAngle, { deg: shownDeg(pick.yaw, id), target: Math.abs(YAW[id]) });
    el.querySelectorAll('.strip button').forEach(b => b.setAttribute('aria-pressed', frames[+b.dataset.i] === pick)); };
  el.querySelector('.strip').onclick = e => { const b = e.target.closest('button'); if (b) { pick = frames[+b.dataset.i]; show(); } };
  el.querySelector('#fr-go').onclick = () => { pick.full.toBlob(b => { closeSheet(el, { remove: true }); take(id, new File([b], `${id}-kare.jpg`, { type: 'image/jpeg' })); }, 'image/jpeg', .92); };
  show();
}

document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]'); if (!b) return;
  const id = b.closest('[data-slot]')?.dataset.slot;
  if (b.dataset.act === 'many') openManyDrop();
  if (b.dataset.act === 'frame') liveSearch(id);
  if (b.dataset.act === 'vedit') openVideoEditor();
  if (b.dataset.act === 'keep') { scene[id] = { ...scene[id], suggest: null }; render(); }
}, sig);
// Files dragged over the page: the strip turns dark and says where to drop.
let overT = 0;
document.addEventListener('dragover', e => { const m = $('#many'); if (e.target.closest('#many')) e.preventDefault(); if (!m.classList.contains('over')) { m.classList.add('over'); m.querySelector('p').textContent = S.upload.many.dropHere; } clearTimeout(overT); overT = setTimeout(() => { m.classList.remove('over'); m.querySelector('p').textContent = S.upload.many.strip; }, 300); }, sig);

// Drag over a slot: the tile darkens one tone.
document.addEventListener('dragover', e => { const s = e.target.closest('.slot'); document.querySelectorAll('.slot.drag').forEach(x => x !== s && x.classList.remove('drag')); if (s) { e.preventDefault(); s.classList.add('drag'); } }, sig);
document.addEventListener('drop', e => { e.preventDefault(); if (e.target.closest('#many')) { bulk([...e.dataTransfer.files]); } const s = e.target.closest('.slot'); document.querySelectorAll('.slot.drag').forEach(x => x.classList.remove('drag')); if (s && s.dataset.slot !== 'extra' && e.dataTransfer.files[0]) take(s.dataset.slot, e.dataTransfer.files[0]); }, sig);
// A file let go outside the drop places stays on this page: the browser would leave the app to show it (QA, 6 Dec).
document.addEventListener('dragover', e => { if (!e.dataTransfer?.types?.includes('Files')) return; e.preventDefault(); if (!e.target.closest?.('.slot, #many, .g-pose:not(.cam), #md-zone, #x-drop')) e.dataTransfer.dropEffect = 'none'; }, sig);
document.addEventListener('drop', e => { if (e.dataTransfer?.types?.includes('Files')) e.preventDefault(); }, sig);
// Drop a photo on the step's pose (MC, 6 Dec): it goes to that step's slot, as Klasörden seç would.
document.addEventListener('dragover', e => { const p = e.target.closest?.('.g-pose:not(.cam)'); document.querySelectorAll('.g-pose.over').forEach(x => x !== p && x.classList.remove('over')); if (p) { e.preventDefault(); p.classList.add('over'); } }, sig);
document.addEventListener('dragleave', e => { const p = e.target.closest?.('.g-pose'); if (p && !p.contains(e.relatedTarget)) p.classList.remove('over'); }, sig);
document.addEventListener('drop', e => { const p = e.target.closest?.('.g-pose:not(.cam)'); if (!p) return; p.classList.remove('over'); const id = p.closest('[data-slot]')?.dataset.slot, f = e.dataTransfer.files[0]; if (id && f) take(id, f); }, sig);
// Several photos (MC, 6 Dec): Fotoğrafları seç opens a large drop area, "Sürükle bırak ya da [Dosyaları seç]", instead
// of going straight to the file picker.
function openManyDrop() {
  const M = S.upload.many;
  const el = sheet('many-drop', `<div class="head"><h2 class="h2" style="margin:0">${M.sheetTitle}</h2><p class="small muted" style="margin:0">${M.strip}</p></div>
    <div class="md-zone" id="md-zone"><p>${M.dropOr}</p><button type="button" class="btn btn-primary" data-md-pick>${M.choose}</button></div>
    <div class="foot"><button type="button" class="btn" data-close>${S.app.cancel}</button></div>`);
  const z = el.querySelector('#md-zone');
  z.addEventListener('dragover', e => { e.preventDefault(); z.classList.add('over'); });
  z.addEventListener('dragleave', e => { if (!z.contains(e.relatedTarget)) z.classList.remove('over'); });
  z.addEventListener('drop', e => { e.preventDefault(); e.stopPropagation(); const f = [...e.dataTransfer.files]; closeSheet(el, { remove: true }); if (f.length) bulk(f); });
  el.querySelector('[data-md-pick]').addEventListener('click', () => { closeSheet(el, { remove: true }); manyPicker.click(); });
}

// Shots kept on the capture guide (/cek) go up as if chosen here.
for (const [id, f] of Object.entries(ctx.shots || {})) if (f) id === 'extra' ? sendExtra(f) : take(id, f);
}
