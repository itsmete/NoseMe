// Upload screen (F1, F2): three required photo slots with pose drawings, optional profiles and video,
// QC warnings per slot, compress or clip before upload, start the job. docs/API.md 3.1 to 3.3.
import "./dialog-scrim.css"; // its own file: also on the drafted screens, where style.css is off
import { analyzePhoto, visionReady } from "./analysis/analyze";
import type { Aim } from "./capture";
import { camButton, type CardCamera, cardCamera, cameraSheet, liveButtons } from "./card-camera";
import { frameAngle, frameTimes, frameWanted, nearestFrame, readableFrames, readFrames, retryable, retryPending } from "./analysis/assist";
import { placeDrops, type DropPlan } from "./analysis/drop";
import type { PhotoSlot } from "./analysis/pose";
import { applyMove, frozenFiles, suggestMove, type Suggestion } from "./analysis/relocate";
import { dropKey } from "./drop-key";
import { api, ApiError } from "./api";
import { angleChip, applyCapture, type Extra, extraQc, extrasApi, newExtraId, setExtrasApi, slotAngle } from "./extras";
import { extraTiles, optionalFoot, optionalHead } from "./extras-view";
import { unlockSound } from "./shutter";
import { cameraAvailable } from "./webcam";
import { closeMs, onScrim } from "./confirm";
import { h } from "./dom";
import { heicPreview, isHeic, markUnreadable } from "./heic";
import { canClip, checkFile, clipVideo, compressPhoto, fileType, videoFix, videoSeconds } from "./media";
import { videoEditor } from "./video-edit";
import { hasError, warningsFor } from "./qc";
import { startOutcome } from "./start";
import { topbar } from "./topbar";
import { barText, busyIcon, busyLabel, extraUpState, fileMeta, finalPlacement, guideStep, helpLimits, menuStep, nextStep, placeRows, profileMissing, poseSilhouette, removeKind, searchSpent, slotActionKinds, slotLook, slotStatus, statusIcon, stepActions, stepDone, STEPS, type StepState, stripText, tileEnter, tileKeys, tipIcon, tooBigView, TURN, turnNext, type Work, workView } from "./upload-view";
import { slotText, t } from "./strings";
import type { Capture, Job, Limits, QcWarning, Slot } from "./types";
import { REQUIRED_SLOTS, SLOTS } from "./types";

export type ExtraGoneOutcome = { kind: "gone" } | { kind: "capture"; capture: Capture } | { kind: "unknown" };

/**
 * A 404 adding or removing an extra can mean the capture is gone, or just that one extra is (another tab already
 * removed it): unlike a slot's `remove_input`, `remove_extra` has no "nothing to remove" 200 (#425 review). Ask the
 * capture itself; a 404 there means it is really gone, a capture means apply it, with no DOM so it can be tested.
 */
export async function extraGoneOutcome(captureId: string, api: { getCapture: (id: string) => Promise<Capture> }): Promise<ExtraGoneOutcome> {
  try {
    return { kind: "capture", capture: await api.getCapture(captureId) };
  } catch (e) {
    if (e instanceof ApiError && e.code === "not_found") return { kind: "gone" };
    return { kind: "unknown" }; // the check itself failed (a lost connection): fall back to the usual top line
  }
}

// The pose sign's angle per slot; positive shows the person's right cheek (the draft's sign).
const YAW: Record<Slot, number | null> = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90, video: null };
const PHOTO_SLOTS: PhotoSlot[] = ["front", "right45", "left45", "right90", "left90"]; // the placement row's slot menu
// The video tile's turn arrow (design #352): only the near half of the orbit, a solid band round the head with its
// arrowhead, seen from a little above so its top shows as a lighter face (right to left). No far, dotted half.
const TURN_MARKUP = (() => {
  const cx = 60, cy = 17, k = 0.26, R = 54, T = 6, H = 6, Hh = 10.5, a0 = 18, a1 = 132, tip = 164;
  const P = (r: number, a: number, dy: number) => [cx + r * Math.cos((a * Math.PI) / 180), cy + r * Math.sin((a * Math.PI) / 180) * k + dy];
  const arc = (r: number, from: number, to: number, dy: (u: number) => number, n = 24) =>
    Array.from({ length: n + 1 }, (_, i) => P(r, from + ((to - from) * i) / n, dy(i / n)));
  const d = (pts: number[][]) => "M" + pts.map((q) => q[0]!.toFixed(1) + " " + q[1]!.toFixed(1)).join("L") + "Z";
  const up = () => -H / 2, dn = () => H / 2, hu = (u: number) => -Hh * (1 - u), hl = (u: number) => Hh * u; // head edges, base to tip
  return `<path class="side" d="${d([...arc(R, a0, a1, up), ...arc(R - T, a1, a0, up)])}"/>`
    + `<path class="side" d="${d([...arc(R, a1, tip, hu, 12), ...arc(R - T, tip, a1, (u) => hu(1 - u), 12)])}"/>`
    + `<path class="top" d="${d([...arc(R, a0, a1, up), ...arc(R, a1, a0, dn)])}"/>`
    + `<path class="top" d="${d([...arc(R, a1, tip, hu, 12), ...arc(R, tip, a1, hl, 12)])}"/>`;
})();
function turnArrow(): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("class", "turn");
  el.setAttribute("viewBox", "0 0 120 40");
  el.setAttribute("aria-hidden", "true");
  el.innerHTML = TURN_MARKUP; // fixed markup
  return el;
}
// The "Yönet" menu's 18 px line icons (#183 draft).
const MENU = {
  shrink: '<path d="M2.5 7V2.5H7M15.5 11v4.5H11"/><path d="M10.5 3.5h4v4M3.5 10.5v4h4" opacity=".45"/><path d="M14.5 3.5L10 8M3.5 14.5L8 10"/>',
  clip: '<rect x="2" y="4.5" width="14" height="9" rx="2"/><path d="M11 4.5v9" stroke-dasharray="1.6 2"/>',
  other: '<path d="M3 6.5h9.5l-3-3M15 11.5H5.5l3 3"/>',
  remove: '<path d="M3.5 5h11M7 5V3.5h4V5M5 5l.8 9.5h6.4L13 5"/>',
};
// The helpers' line icons (#196 draft): a photo stack, an arrow to the other slot, a film strip.
const STACK = '<rect x="6" y="5" width="11" height="14" rx="2"/><path d="M4 16V5a2 2 0 0 1 2-2h8"/><circle cx="11.5" cy="10.5" r="2"/><path d="M8.5 16.5c.6-1.6 1.6-2.4 3-2.4s2.4.8 3 2.4"/>';
const ARROW = '<path d="M2.5 8h10M9 4.5L12.5 8 9 11.5"/>';
const PICT = '<rect x="3" y="4" width="16" height="14" rx="2.5"/><circle cx="8" cy="9" r="1.6"/><path d="M3.5 16l5-4.5 3.5 3 2.5-2 4 3.5"/>';
// Fotoğraf seç: a folder, its front half open toward us (design #352).
const FILE = '<path d="M2 12.6V3.4h4l1.5 1.6h5.1v2"/><path d="M2 12.6l2.2-5.6h10.2l-2.2 5.6z"/>';
const CAM = '<path d="M2 5.5h2.6L6 3.5h4l1.4 2H14v7H2z"/><circle cx="8" cy="9" r="2.3"/>';
const FILM = '<rect x="2" y="3" width="12" height="10" rx="2"/><path d="M5 3v10M11 3v10M2 6.5h3M2 9.5h3M11 6.5h3M11 9.5h3"/>';
function svgIcon(markup: string, viewBox = "0 0 18 18"): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("viewBox", viewBox);
  el.setAttribute("aria-hidden", "true");
  el.innerHTML = markup; // fixed markup from this file, never data
  return el;
}
// The step by step view's line icons (drafts/upload.html): back, plus and the pill's tick; drawn with their own stroke.
const BACK = '<path d="M13.5 8h-10M7 4.5L3.5 8 7 11.5"/>';
const PLUS = '<path d="M8 2.5v11M2.5 8h11"/>';
const CHECK = '<path d="M3.5 8.5l3 3 6-7"/>';
function lineIcon(markup: string, width = "1.6", round = true): SVGElement {
  const el = svgIcon(markup, "0 0 16 16");
  for (const [k, v] of Object.entries({ fill: "none", stroke: "currentColor", "stroke-width": width, "stroke-linejoin": "round" })) el.setAttribute(k, v);
  if (round) el.setAttribute("stroke-linecap", "round");
  return el;
}

interface Ask { file: File; view: ReturnType<typeof tooBigView>; mode: Work["mode"]; total: number; run: () => Promise<File> }
interface Frame { url: string; file: File; yaw: number }
// A frame search reads `n` of `total` frames; it ends in the strip or in `none` (no fitting frame) or `unreadable`.
interface Search { n: number; total: number }
interface SlotState {
  busy?: string; progress?: number; work?: Work; error?: string; failed?: string; lost?: boolean; ask?: Ask; retry?: () => void;
  search?: Search; noFrame?: "none" | "unreadable"; frames?: { list: Frame[]; pick: number; best: number };
}

export interface UploadCtx {
  limits: Limits;
  capture: Capture | null;
  setCapture(c: Capture | null): void;
  startJob(job: Job): void;
  /** Asks, deletes the person's data on the server, and returns to an empty upload screen. */
  wipe(): void;
  notice?: string;
  /** Shots kept on the capture guide: uploaded as the screen opens, as if picked here. */
  shots?: Partial<Record<PhotoSlot, File>>;
  /** Replaced in tests; the default measures the head angle in the browser. */
  analyze?: typeof analyzePhoto;
  /** The capture is gone on the server (deleted or expired): forget it and say so (DK code check E). */
  gone?(): void;
}

/**
 * Whatever already has one of these keeps its place across the plain redraws that progress ticks every 50 ms
 * force (DK I): no destructive action chose a different target, so the same kind of control in the same slot
 * does. A key is tried first since two controls can otherwise share a class (Değiştir and Kaldır are both
 * `button.link`): without one, the first match wins and focus silently lands on the wrong control.
 */
export function routineFocus(el: Element): string | null {
  for (const attr of ["data-key", "data-head", "data-cam", "data-menu"]) { const v = el.getAttribute(attr); if (v !== null) return `[${attr}="${v}"]`; }
  const act = el.closest<HTMLElement>("[data-act]")?.dataset.act;
  const cls = el.className.trim().split(/\s+/).filter(Boolean).join(".");
  return act && el.tagName === "BUTTON" && cls ? `[data-act="${act}"] button.${cls}` : null;
}

/** Draws the upload screen into `root`. Returns a cleanup: late answers then change nothing, and the previews are freed. */
export function uploadScreen(root: HTMLElement, ctx: UploadCtx): () => void {
  const state = Object.fromEntries(SLOTS.map((s) => [s, {}])) as Record<Slot, SlotState>;
  const previews = new Map<Slot, string>();
  const tileSeen = new Map<Slot, { pic: string; meta: string }>(); // each tile's last picture and text (#319)
  // After a reload the server already has these; show them again instead of only the ones added this tab (DK H).
  let extras: Extra[] = (ctx.capture?.extras ?? []).map((e) => ({ key: e.id, id: e.id, file: null, state: "done", ...extraQc(ctx.capture!, e.id) }));
  const extraPics = new Map<string, string>(); // row 25: any number, from any angle (#249)
  let extraKeys = 0;
  setExtrasApi({ // docs/API.md (#265): one photo per request, on this screen's capture
    add: async (file, onProgress) => api.addExtra((await capture()).id, file, file.name, onProgress),
    remove: async (id) => api.removeExtra((await capture()).id, id),
  });
  const previewFiles = new Map<Slot, File>(); // the file behind each preview, so a HEIC one can be decoded (#139)
  const heicSlots = new Map<Slot, "decoding" | "failed">(); // a HEIC preview being decoded, or one that could not be (#811)
  const heicExtras = new Map<string, "decoding" | "failed">();
  // Files and measured slots live only in this tab's memory: after a reload there is nothing to suggest.
  const files = new Map<Slot, File>();
  const measured = new Map<Slot, PhotoSlot | null>();
  const analyze = ctx.analyze ?? analyzePhoto;
  let screen: HTMLElement | undefined;
  let video: File | undefined; // kept to offer frames from it; it is uploaded unchanged
  const tried = new Map<Slot, File>(); // the video each slot searched in vain: not offered again (MC, #150)
  // A reading drop, or its plan: per placed row the slot the person keeps (null: "Yüklenmesin") and the measured yaw.
  let drop: { files: File[]; plan: DropPlan; choice: (PhotoSlot | "extra" | null)[]; yaws: (number | null)[] } | "busy" | null = null;
  let dragging = false; // files are being dragged over the page: the strip turns dark
  let dragEnd = 0;
  const thumbs = new Map<File, string>(); // the placement rows' thumbnails, freed when the rows go
  const thumbOf = (file: File) => {
    if (!thumbs.has(file)) thumbs.set(file, URL.createObjectURL(file));
    return thumbs.get(file)!;
  };
  const thumb = (index: number) => thumbOf((drop as { files: File[] }).files[index]!);
  // A picture this browser can show: any image but an undecoded HEIC (a decoded one has its JPEG in `thumbs`).
  const showable = (file: File) => thumbs.has(file) || (file.type.startsWith("image/") && !isHeic(file));
  const freeThumbs = () => { thumbs.forEach((u) => URL.revokeObjectURL(u)); thumbs.clear(); };
  let queue = Promise.resolve();
  let starting = false;
  let closed = false; // set by the cleanup: since the screen uploads shots by itself, nothing may land after it
  let menuOpen: Slot | null = null; // the slot whose "Yönet" menu is open
  // Stills of the demo head (#183), made once after the first render; null keeps the silhouettes (#242).
  let stills: Record<number, string> | null = null, noStills = false; // no demo head (404, no WebGL): the silhouettes stand still
  let turn: [number, 1 | -1] = [4, 1];
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let topError = ctx.notice ?? "";

  // Every change of a slot's state goes through here, so a frame strip that is replaced frees its images.
  const set = (slot: Slot, next: SlotState) => {
    state[slot].frames?.list.forEach((f) => URL.revokeObjectURL(f.url));
    state[slot] = next;
  };

  // A HEIC photo never goes into <img> undecoded (#811): the breathing silhouette shows while heic2any decodes it,
  // then the JPEG fades in (tileEnter); if decoding fails, the still silhouette stays.
  const setPreview = (slot: Slot, file: File | null) => {
    const old = previews.get(slot);
    if (old) URL.revokeObjectURL(old);
    previews.delete(slot);
    heicSlots.delete(slot);
    if (file && slot !== "video") previewFiles.set(slot, file);
    else return void previewFiles.delete(slot);
    if (!isHeic(file)) return void previews.set(slot, URL.createObjectURL(file));
    heicSlots.set(slot, "decoding");
    heicPreview(file).then((jpeg) => {
      if (closed || previewFiles.get(slot) !== file) return;
      previews.set(slot, URL.createObjectURL(jpeg));
      heicSlots.delete(slot);
      render();
    }, () => {
      if (closed || previewFiles.get(slot) !== file) return;
      heicSlots.set(slot, "failed");
      render();
    });
  };

  // The browser could not show a slot's preview (HEIC is decoded before it ever gets here): the still silhouette
  // (#260) stands in, nothing is loading any more.
  // Remembered as failed, so the next render shows the still silhouette and never the broken <img> again (#361 review).
  const unreadable = (slot: Slot, img: HTMLImageElement) => {
    markUnreadable(previews, heicSlots, slot);
    img.replaceWith(poseSilhouette(YAW[slot], true));
  };
  // The same for an extra the browser cannot draw.
  const extraUnreadable = (key: string) => markUnreadable(extraPics, heicExtras, key);

  function remember(slot: Slot, file: File | null) {
    setPreview(slot, file);
    measured.delete(slot);
    if (slot === "video") video = file ?? undefined;
    if (!file || slot === "video") return void files.delete(slot);
    files.set(slot, file);
    // After the upload and in the background, so it never delays the person.
    analyze(file).then((result) => {
      // The person may have started the job meanwhile: never draw this screen over the next one.
      if (!screen?.isConnected || files.get(slot) !== file || !result || !("slot" in result)) return;
      measured.set(slot, result.slot);
      render();
    });
  }

  function move(suggestion: Suggestion) {
    const put = async (slot: PhotoSlot, file: File) => {
      const c = await api.upload((await capture()).id, slot, file, file.name);
      if (closed) throw new Error("closed"); // deleted meanwhile: nothing is kept (DK code check A)
      ctx.setCapture(c);
      remember(slot, file);
    };
    const file = frozenFiles(suggestion, (slot) => files.get(slot)); // a retry swaps the same two files (DK C)
    run(suggestion.from, t.moving, () => applyMove(suggestion, {
      file,
      upload: put,
      remove: async (slot) => {
        const c = await api.removeInput(ctx.capture!.id, slot);
        if (closed) throw new Error("closed");
        ctx.setCapture(c);
        remember(slot, null);
      },
    }));
  }

  function moveBox(slot: Slot) {
    if (slot === "video") return null;
    const s = suggestMove(slot, measured.get(slot), (to) => files.has(to) || !!ctx.capture?.inputs[to],
      (to) => measured.get(to), (to) => files.has(to));
    if (!s) return null;
    const busy = !!state[s.from].busy || !!state[s.to].busy;
    // #196: a lavender box in the tile, never a silent change.
    return h("div", { class: "suggest" }, h("p", {}, svgIcon(ARROW, "0 0 16 16"), h("span", {}, (s.swap ? t.swapAsk : t.moveAsk)(slotText[s.to].label))),
      h("div", { class: "row" }, h("button", { class: "btn btn-small", disabled: busy, onclick: () => move(s) }, s.swap ? t.swap : t.move),
        h("button", { class: "link", onclick: () => { measured.delete(slot); render(); } }, t.keep)));
  }

  async function dropped(list: File[]) {
    if (!list.length || drop === "busy") return;
    drop = "busy";
    const mine = reading = { files: list, done: 0, yaws: [] as (number | null)[] }; // the sheet lists them and counts "3 / 6" (drafts/upload.html)
    render();
    const items = [];
    const model = ctx.analyze ? true : await visionReady(); // no face model here: say so, never blame the browser (#408)
    for (const file of list) { // one by one: MediaPipe runs one image at a time
      let photo = ctx.limits.photo.types.includes(fileType(file));
      const key = await dropKey(file).catch(() => { photo = false; return `${file.name}:${file.size}`; }); // a folder: not a photo
      // HEIC is decoded first, so the angle can be read outside Apple (#408); the original still uploads.
      const readable = photo && model && isHeic(file) ? await heicPreview(file).catch(() => file) : file; // no model: no decode either
      if (readable !== file) { const old = thumbs.get(file); if (old) URL.revokeObjectURL(old); thumbs.set(file, URL.createObjectURL(readable)); } // the card shows the JPEG (#411 review)
      const analysis = photo && model ? await analyze(readable).catch(() => null) : null;
      items.push({ key, photo, noModel: photo && !model, analysis });
      if (reading !== mine) return; // Vazgeç while reading
      mine.yaws.push(analysis && "angles" in analysis ? analysis.angles.yaw : null);
      mine.done++;
      syncSheet();
    }
    reading = null;
    if (closed || !screen?.isConnected) return; // the job started meanwhile
    const plan = placeDrops(items, (slot) => !ctx.capture?.inputs[slot] && !state[slot].busy);
    const yaws = items.map((i) => (i.analysis && "angles" in i.analysis ? i.analysis.angles.yaw : null));
    drop = { files: list, plan, choice: placeRows(plan, !!extrasApi()).rows.map((r) => r.slot), yaws };
    render();
    placeDlg?.querySelector<HTMLElement>("#place-title")?.focus(); // the result: focus on its title
  }

  function dropBox() {
    const input = h("input", { type: "file", multiple: true, hidden: true, accept: [...ctx.limits.photo.types, ".heic", ".heif"].join(","),
      onchange: (e) => dropped([...((e.target as HTMLInputElement).files ?? [])]) }) as HTMLInputElement;
    // #196: a quiet strip above the tiles; it turns dark while files are dragged over the page.
    const zone = h("section", { class: `many${dragging ? " over" : ""}`,
      ondragover: (e) => e.preventDefault(),
      ondrop: (e) => { e.preventDefault(); clearTimeout(dragEnd); dragging = false; dropped([...((e as DragEvent).dataTransfer?.files ?? [])]); } },
      h("span", { class: "ic" }, svgIcon(STACK, "0 0 22 22")), h("p", {}, stripText(drop === "busy", dragging)), input,
      h("button", { class: "btn btn-small", disabled: !!drop, onclick: () => input.click() }, t.pickMany));
    return zone;
  }

  // Several photos: a sheet over the page (drafts/upload.html openPlacement, MC via main, bus #1021): first the reading
  // list with shimmering thumbs and "3 / 6", then the result. Vazgeç, Esc and a click outside cancel it.
  let reading: { files: File[]; done: number; yaws: (number | null)[] } | null = null;
  let placeDlg: HTMLDialogElement | null = null;
  const cancelPlace = () => { reading = null; drop = null; freeThumbs(); render(); };
  function syncSheet() {
    const want = reading || (drop && drop !== "busy");
    if (!want) {
      const d = placeDlg;
      placeDlg = null;
      if (d && !d.classList.contains("out")) { d.classList.add("out"); setTimeout(() => { d.close(); d.remove(); }, closeMs(matchMedia("(prefers-reduced-motion: reduce)").matches)); }
      return;
    }
    if (!placeDlg) {
      const d = placeDlg = h("dialog", { class: "scrim pick placement", "aria-labelledby": "place-title" }, h("div", { class: "sheet" })) as HTMLDialogElement;
      d.addEventListener("click", (e) => { if (onScrim(e.target, d)) cancelPlace(); });
      d.addEventListener("cancel", (e) => { e.preventDefault(); cancelPlace(); });
      document.body.append(d);
      d.showModal();
    }
    const sheet = placeDlg.firstElementChild!;
    if (reading) {
      // MC, 6 Dec: each row starts as a silhouette and fills in place when its photo is read; nothing redraws.
      if (sheet.querySelectorAll(".place .item").length === reading.files.length) return readRows(sheet, reading);
      sheet.replaceChildren(...readingContent(reading));
      return readRows(sheet, reading);
    }
    const settle = sheet.classList.contains("reading"); // the same box becomes the placement, its rows easing in
    sheet.classList.remove("reading");
    sheet.replaceChildren(...placeContent());
    if (settle) sheet.querySelector(".place")?.classList.add("settle");
  }
  function readingContent(r: { files: File[] }) {
    placeDlg!.firstElementChild!.classList.add("reading");
    return [h("div", { class: "head" }, h("h2", { class: "h2", id: "place-title", tabindex: "-1" }, t.dropReading),
      h("p", { class: "small muted", "data-count": "" })),
      h("div", { class: "place" }, ...r.files.map((f) => h("div", { class: "item waiting" },
        h("span", { class: "th wait" }, poseSilhouette(0, true)), h("span", { class: "txt" }, h("b", {}), h("span", {}, f.name))))),
      h("div", { class: "foot" }, h("button", { class: "btn", onclick: cancelPlace }, t.cancel),
        h("button", { class: "btn btn-primary", disabled: true }, t.dropConfirm(0)))];
  }
  // The rows read so far get their picture (or stay a still silhouette when it cannot be shown) and their angle.
  function readRows(sheet: Element, r: { files: File[]; done: number; yaws: (number | null)[] }) {
    sheet.querySelector("[data-count]")!.textContent = `${r.done} / ${r.files.length}`;
    sheet.querySelectorAll<HTMLElement>(".place .item.waiting").forEach((it) => {
      const i = [...it.parentElement!.children].indexOf(it);
      if (i >= r.done) return;
      const f = r.files[i]!, yaw = r.yaws[i] ?? null, th = it.querySelector<HTMLElement>(".th")!;
      th.classList.remove("wait");
      if (showable(f)) { th.replaceChildren(); th.style.backgroundImage = `url(${thumbOf(f)})`; }
      it.querySelector("b")!.textContent = yaw === null ? "" : angleChip(yaw, null);
      it.classList.replace("waiting", "read");
    });
  }

  function placeContent(): HTMLElement[] {
    if (!drop || drop === "busy") return [];
    const { files: list, plan, choice, yaws } = drop;
    const { rows, skipped } = placeRows(plan, !!extrasApi()); // a photo no slot takes can be an extra (#367)
    const open = (s: PhotoSlot | "extra") => s === "extra" || (!ctx.capture?.inputs[s] && !state[s].busy);
    const final = finalPlacement(rows, choice, open);
    const cancel = cancelPlace;
    const confirm = () => {
      // Nothing was uploaded before this click. A slot filled meanwhile keeps its photo.
      for (const { slot, index } of final) if (slot !== "extra" && open(slot)) picked(slot, list[index]!);
      const extraFiles = final.filter((f) => f.slot === "extra").map((f) => list[f.index]!);
      if (extraFiles.length) addExtras(extraFiles);
      cancel();
    };
    const menu = (k: number) => h("select", { "aria-label": list[rows[k]!.index]!.name,
      onchange: (e) => {
        choice[k] = ((e.target as HTMLSelectElement).value || null) as PhotoSlot | "extra" | null;
        syncSheet();
        placeDlg?.querySelectorAll<HTMLElement>(".place select")[k]?.focus(); // rebuilt: keep the person's place
      } },
      ...PHOTO_SLOTS.map((s) => h("option", { value: s, selected: choice[k] === s }, slotText[s].label)),
      extrasApi() ? h("option", { value: "extra", selected: choice[k] === "extra" }, t.extras.asExtra) : null,
      h("option", { value: "", selected: choice[k] === null }, t.dropSkip));
    const title = (k: number, index: number) => (choice[k] ?? rows[k]!.slot) === "extra"
      ? `${t.extras.asExtra} · ${yaws[index] == null ? t.extras.noAngle : angleChip(yaws[index]!, null)}`
      : t.dropAngle(slotText[(choice[k] ?? rows[k]!.slot) as PhotoSlot].label, yaw(index));
    // One row per photo with its thumbnail, slot and file name; the ones it could not place under "Yerleştirilemedi".
    const row = (index: number, title: string, note: string, pick: HTMLElement | null, skip = false) => h("div", { class: `item${skip ? " skip" : ""}` },
      !showable(list[index]!) ? h("span", { class: "th" }, svgIcon(PICT, "0 0 22 22")) // no picture to show: the draft's icon
        : h("span", { class: "th", style: `background-image:url(${thumb(index)})` }), h("span", { class: "txt" }, h("b", {}, title), h("span", {}, note)), pick);
    const yaw = (index: number) => Math.round(Math.abs(yaws[index] ?? 0));
    return [h("div", { class: "head" }, h("h2", { class: "h2", id: "place-title", tabindex: "-1" }, t.dropTitleN(list.length)),
      h("p", { class: "small muted" }, rows.length ? t.dropLead : t.dropNone)),
      h("div", { class: "place" },
      // A row that will not upload (Yüklenmesin, its slot taken by an earlier row or filled meanwhile) looks dimmed.
      ...rows.map(({ index }, k) => row(index, title(k, index), list[index]!.name, menu(k), !final.some((f) => f.index === index))),
      skipped.length ? h("h3", { class: "kicker" }, t.dropSkippedTitle) : null,
      ...skipped.map(({ index, reason }) => row(index, t.dropReason[reason as keyof typeof t.dropReason], list[index]!.name, null, true))),
      h("div", { class: "foot" }, h("button", { class: "btn", onclick: cancel }, t.cancel),
        h("button", { class: "btn btn-primary", disabled: !final.length, onclick: confirm }, t.dropConfirm(final.length)))];
  }

  async function takeFrame(slot: PhotoSlot, from: File) {
    const search: Search = { n: 0, total: 0 };
    const mine = () => state[slot].search === search && !closed && !!screen?.isConnected; // Vazgeç drops the search
    // Only a search that found nothing hides the offer for this video; Vazgeç keeps it (MC, #150).
    const end = (st: SlotState) => { if (searchSpent(st)) tried.set(slot, from); set(slot, st); };
    set(slot, { search });
    render();
    try {
      const frames = await readFrames(from, frameTimes((await videoSeconds(from)) ?? 0, 12), analyze, (n, total) => {
        if (!mine()) return false;
        Object.assign(search, { n, total });
        render();
        return true;
      });
      if (!frames) return;
      const measured = frames.map((f) => f.analysis);
      const pick = nearestFrame(measured, slot);
      // The strip shows only frames whose angle can be read; the nearest to the target comes selected.
      const readable = readableFrames(measured);
      const list = readable.map((i) => ({ url: URL.createObjectURL(frames[i]!.image),
        file: new File([frames[i]!.image], `${slot}-video.jpg`, { type: "image/jpeg" }),
        yaw: (measured[i] as { angles: { yaw: number } }).angles.yaw }));
      const best = pick === null ? -1 : readable.indexOf(pick);
      end(best < 0 ? { noFrame: "none" } : { frames: { list, pick: best, best } });
    } catch {
      if (!mine()) return;
      end({ noFrame: "unreadable" });
    }
    render();
  }

  function frameBox(slot: PhotoSlot, st: SlotState) {
    const { list, pick, best } = st.frames!;
    const chosen = list[pick]!;
    const done = (use: boolean) => {
      const file = list[st.frames!.pick]!.file;
      focusAt = `[data-head="${slot}"]`; // the box and its buttons go
      screen?.querySelector<HTMLElement>(focusAt)?.focus({ preventScroll: true }); // before the box goes
      set(slot, {});
      if (use) upload(slot, file); else render();
    };
    // A frame turned the other way says so, never the target number (main-rev1 on #412).
    const angleText = (a: ReturnType<typeof frameAngle>) => (a.otherSide ? t.capOtherSide(a.target) : t.frameAngle(a.deg, a.target));
    const angle = frameAngle(chosen.yaw, slot);
    const img = h("img", { src: chosen.url, alt: "" }) as HTMLImageElement;
    const chip = h("span", { class: "chip read" }, angle.close ? "✓ " : "", angleText(angle));
    // A slider through the readable frames (MC via TM, 6 Dec), in place of the strip. Moving it changes only the preview
    // and its angle chip, so a drag is never cut by a render; the dot under it marks the frame nearest the target.
    const show = (i: number) => {
      st.frames!.pick = i;
      const f = list[i]!, a = frameAngle(f.yaw, slot);
      img.src = f.url;
      chip.textContent = `${a.close ? "✓ " : ""}${angleText(a)}`;
      slider.setAttribute("aria-valuetext", angleText(a)); // read out as the angle, not "3"
    };
    const slider = h("input", { type: "range", min: "0", max: String(list.length - 1), step: "1", value: String(pick),
      "aria-label": t.frameScrub, "aria-valuetext": angleText(angle),
      oninput: (e) => show(Number((e.target as HTMLInputElement).value)) }) as HTMLInputElement;
    const near = h("span", { class: "near", "aria-hidden": "true" });
    near.style.left = `${list.length > 1 ? (best / (list.length - 1)) * 100 : 50}%`;
    const box = h("div", { class: "frames", role: "dialog", tabindex: "-1", "aria-label": t.fromVideoTitle(slotText[slot].label),
      onkeydown: (e) => {
        const key = (e as KeyboardEvent).key;
        if ((key === "ArrowLeft" || key === "ArrowRight") && e.target !== slider) { // the slider moves by itself
          e.preventDefault();
          slider.value = String(Number(slider.value) + (key === "ArrowLeft" ? -1 : 1));
          show(Number(slider.value));
        } else if (key === "Enter" && !(e.target instanceof HTMLButtonElement)) done(true); // a button does its own
        else if (key === "Escape") done(false);
      } },
      h("div", {}, h("h3", { class: "h2", tabindex: "-1" }, t.fromVideoTitle(slotText[slot].label)),
        h("p", { class: "small mid" }, t.fromVideoLead(slotText[slot].label))),
      h("div", { class: "preview" }, img, chip),
      h("div", { class: "scrub" }, slider, near),
      h("div", { class: "foot" }, h("span", { class: "small muted note" }, t.videoStays),
        h("div", { class: "pair" }, h("button", { class: "btn", onclick: () => done(false) }, t.cancel),
          h("button", { class: "btn btn-primary", onclick: () => done(true) }, t.useFrame))));
    queueMicrotask(() => { if (box.isConnected && !box.contains(document.activeElement)) box.querySelector<HTMLElement>("h3")!.focus(); }); // Escape cancels
    return box;
  }

  // The camera in place (card-camera.ts, drafts/upload.html): "Kamerayı aç" turns the step card's picture into the
  // finder, which stays on from step to step until Kamerayı kapat, the ready card or the tiles. A tile's "Fotoğraf çek"
  // opens the same finder in a sheet, for that slot or an extra. One camera at a time.
  let cam: CardCamera | null = null;
  let camSheet: { close(): void } | null = null;
  let camRefused = false; // the card's camera was refused: the card says so and offers the folder
  const pickerFor = (aim: Aim) => screen?.querySelector<HTMLInputElement>(aim === "extra" ? ".slot.add:not(.vcard) input[type=file]" : `input[data-pick="${aim}"]`);

  function openCardCamera() {
    if (cam || camSheet) return;
    unlockSound(); // inside the tap, so iOS lets the shutter sound play later
    camRefused = false;
    const mine = cam = cardCamera(analyze, () => {
      if (mine.denied) { closeCardCamera(); camRefused = true; }
      render();
    });
    render();
  }
  function closeCardCamera() {
    cam?.stop();
    cam = null;
  }

  function openCamera(aim: Aim) {
    if (camSheet) return;
    unlockSound();
    closeCardCamera();
    camSheet = cameraSheet(aim, analyze, {
      use: (file) => void (aim === "extra" ? addExtras([file]) : picked(aim, file)),
      file: () => pickerFor(aim)?.click(),
      closed: () => {
        camSheet = null;
        render();
        const at = (sel: string) => screen?.querySelector<HTMLElement>(sel);
        (at(`[data-cam="${aim}"]`) ?? at(`[data-head="${aim}"]`))?.focus(); // back where the person was, or its tile once filled
      },
    });
  }

  async function capture(): Promise<Capture> {
    if (!ctx.capture) {
      const c = await api.createCapture();
      if (closed) { // "Verilerimi sil" came while it was being made: delete it too, upload nothing (DK code check A)
        void api.deleteCapture(c.id).catch(() => {});
        throw new Error("closed");
      }
      ctx.setCapture(c);
    }
    return ctx.capture!;
  }

  // Uploads run one after another, so each answer is the newest capture.
  function run(slot: Slot, busy: string, work: () => Promise<Capture | void>, lostText = t.netLostText) {
    set(slot, { busy });
    render();
    queue = queue.then(async () => {
      if (closed) return;
      try {
        const c = await work();
        if (closed) return;
        if (c) ctx.setCapture(c);
        set(slot, {});
        topError = ""; // an older line at the top (a failed extra, a refused camera) is out of date now (DK Q)
      } catch (e) {
        if (closed) return;
        if (e instanceof ApiError && e.code === "not_found" && ctx.gone) return ctx.gone(); // the capture is gone (DK E)
        // A lost connection keeps the file: "Tekrar dene" uploads it again, and so does the connection coming back, once.
        // A full queue (429 queue_full) keeps it the same way: the server's own line, with a retry (DK N).
        const full = e instanceof ApiError && e.code === "queue_full";
        set(slot, retryable(e) ? { error: lostText, lost: true, retry: () => run(slot, busy, work, lostText) }
          : full ? { error: e.message, retry: () => run(slot, busy, work, lostText) }
          : e instanceof ApiError && (e.code === "compress" || e.code === "clip") ? { failed: e.message } // nothing was sent
          : { error: e instanceof ApiError ? e.message : t.unexpectedError });
      }
      render();
    });
  }

  // "Yükleniyor %62" and a bar while the file goes up (drafts/upload.html, #367); at most one redraw per 50 ms, also in
  // a background tab (an animation frame would wait for the tab to show).
  let progressTimer = 0;
  const redrawSoon = () => { progressTimer ||= window.setTimeout(() => { progressTimer = 0; render(); }, 50); };
  const progressOf = (slot: Slot) => (done: number) => { if (state[slot].busy) { state[slot].progress = done; redrawSoon(); } };
  const upload = (slot: Slot, file: File) =>
    run(slot, t.uploading, async () => {
      const c = await api.upload((await capture()).id, slot, file, file.name, progressOf(slot));
      if (closed) return; // no preview URL after the cleanup (DK A)
      remember(slot, file);
      return c;
    });

  async function picked(slot: Slot, file: File) {
    const { limits } = ctx;
    const seconds = slot === "video" ? await videoSeconds(file) : null;
    if (closed) return;
    const check = checkFile(file, slot, limits, seconds);
    const types = (slot === "video" ? limits.video : limits.photo).types.map((x) => x.split("/")[1].toUpperCase());
    if (check.kind === "wrong_type") set(slot, { error: t.wrongType(types.join(", ").replace("QUICKTIME", "MOV")) });
    else if (check.kind === "photo_too_big")
      set(slot, { ask: { file, mode: "shrink", total: 0, view: tooBigView({ kind: "photo", bytes: file.size, maxBytes: limits.photo.max_bytes }),
        run: () => compressPhoto(file, limits.photo.max_bytes).catch(() => Promise.reject(new ApiError("compress", t.compressFailed))) } });
    else if (check.kind === "video_too_big") {
      const { max_seconds: maxSec, max_bytes: maxBytes } = limits.video;
      // Short enough but too big: compress and keep every second. Too long: only clipping helps (it also shrinks).
      const fix = videoFix(check.seconds, maxSec);
      const onlyBig = fix.mode === "compress";
      const sec = fix.seconds;
      const total = Math.round(Math.min(sec, maxSec));
      const progress = (done: number) => {
        const w = state[slot].work;
        if (w && Math.floor(done) !== w.done) { w.done = Math.floor(done); render(); }
      };
      set(slot, canClip()
        ? { ask: { file, mode: onlyBig ? "compress" : "clip", total,
            view: tooBigView({ kind: "video", compress: onlyBig, bytes: file.size, maxBytes, seconds: check.seconds, maxSec }),
            run: () => clipVideo(file, sec, maxBytes, progress).catch(() => Promise.reject(new ApiError("clip", onlyBig ? t.compressVideoFailed : t.clipFailed))) } }
        : { failed: t.clipUnsupported });
    } else return upload(slot, new File([file], file.name, { type: fileType(file) }));
    render();
  }

  function accept(ask: Pick<Ask, "mode" | "total" | "run">, slot: Slot) {
    const work: Work = { mode: ask.mode, done: 0, total: ask.total };
    run(slot, workView(work).label, async () => {
      const file = await ask.run();
      if (closed) return;
      set(slot, { busy: t.uploading });
      render();
      const c = await api.upload((await capture()).id, slot, file, file.name, progressOf(slot));
      if (closed) return; // no preview URL after the cleanup (DK A)
      remember(slot, file);
      return c;
    });
    state[slot].work = work; // the label, and for a video the seconds done, until the upload starts
    render();
  }

  const warningList = (ws: QcWarning[]) => ws.map((w) => h("p", { class: `msg ${w.severity}` }, w.message));
  const STATUS = { ok: ["ok", t.ok], usable: ["usable", t.usable], notOk: ["notOk", t.notOk] } as const;

  function slotCard(slot: Slot, small = !REQUIRED_SLOTS.includes(slot)) {
    const input = ctx.capture?.inputs[slot] ?? null;
    const st = state[slot];
    const look = slotLook(ctx.capture, slot, !!st.busy);
    const filled = look !== "empty" && look !== "busy";
    const isVideo = slot === "video";
    const types = (isVideo ? ctx.limits.video : ctx.limits.photo).types;
    const file = h("input", { type: "file", accept: [...types, ...(isVideo ? [] : [".heic", ".heif"])].join(","), hidden: true, "data-pick": slot,
      onchange: (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) picked(slot, f); } }) as HTMLInputElement;
    const preview = previews.get(slot);
    const glyph = () => poseSilhouette(YAW[slot], noStills); // breathes until the still replaces it (#242), still when none comes
    const chip = slotStatus(st, look);
    const status = chip === "lost" ? h("span", { class: "status failed" }, statusIcon("warning"), t.netLost)
      : chip === "search" ? h("span", { class: "status" }, statusIcon("running"), t.searching)
      : chip === "noFrame" ? h("span", { class: "status mid" }, statusIcon("warning"), st.noFrame === "none" ? t.noFrameTitle : t.videoUnreadableTitle)
      : chip === "failed" ? h("span", { class: "status failed" }, statusIcon("notOk"), t.notSent)
      : chip === "ask" ? h("span", { class: "status" }, statusIcon("warning"), st.ask!.view.label)
      : chip === "busy" ? h("span", { class: "status" }, statusIcon(busyIcon(st.busy!)), busyLabel(st.busy!, st.progress))
      : chip ? h("span", { class: `status${chip === "notOk" ? " failed" : ""}` }, statusIcon(STATUS[chip][0]), STATUS[chip][1]) : null;
    const keys = tileKeys(preview, chip, st), enter = tileEnter(tileSeen.get(slot), keys);
    tileSeen.set(slot, keys);
    const card = h("article", { class: ["slot", ...(small ? ["compact"] : []), ...(filled ? ["filled"] : []), ...enter].join(" "), style: `--o:${2 * SLOTS.indexOf(slot)}`,
      ondragover: (e) => { e.preventDefault(); card.classList.add("drag"); },
      ondragleave: () => card.classList.remove("drag"),
      ondrop: (e) => {
        e.preventDefault();
        card.classList.remove("drag");
        const f = (e as DragEvent).dataTransfer?.files?.[0];
        if (f && !st.busy && !st.ask && !st.frames && !st.search) picked(slot, f);
      } },
      h("div", { class: "pose" }, preview ? h("img", { class: "face loading", src: preview, alt: "", onload: (e) => (e.target as HTMLElement).classList.remove("loading"), onerror: (e) => unreadable(slot, e.target as HTMLImageElement) })
        : heicSlots.has(slot) ? poseSilhouette(YAW[slot], heicSlots.get(slot) === "failed") // a HEIC decoding, or one that could not be
        : !stills ? glyph()
        : slot === "video" ? h("span", { class: "turning" }, h("img", { class: "face guide", "data-turn": "", src: stills[TURN[turn[0]]!]!, alt: "" }), turnArrow())
        : h("img", { class: "face guide", src: stills[YAW[slot]!]!, alt: "" }),
        preview && filled && slotAngle(ctx.capture?.qc ?? null, slot) ? h("span", { class: "chip ang" }, slotAngle(ctx.capture!.qc, slot)!) : null,
        look === "empty" && (slot === "right90" || slot === "left90") ? h("span", { class: "chip sug" }, t.suggested) : null), // a ready pose (#331)
      h("div", { class: "meta" },
        h("div", { class: "name" }, h("h3", { class: "h3", tabindex: "-1", "data-head": slot }, slotText[slot].label), status),
        filled || st.search || st.noFrame || st.ask || st.failed ? null : h("p", { class: "small muted" }, slotText[slot].hint),
        st.error ? h("p", { class: st.lost ? "msg" : "msg error", role: "alert" }, st.error) : null,
        ...(filled ? warningList(warningsFor(ctx.capture!.qc, slot)) : []),
        st.ask ? h("p", { class: "msg" }, st.ask.view.short) : null,
        st.failed ? h("p", { class: "msg" }, st.failed) : null,
        ...(st.work?.total ? workLines(st.work) : []),
        st.noFrame ? h("p", { class: "msg" }, st.noFrame === "none" ? t.noFrame(slotText[slot].label) : t.videoUnreadable) : null,
        st.busy === t.uploading && st.progress !== undefined ? h("div", { class: "meter" }, h("i", { style: `width:${Math.round(st.progress * 100)}%` })) : null,
        st.search ? h("div", { class: "meter" }, h("i", { style: `width:${st.search.total ? (st.search.n / st.search.total) * 100 : 0}%` })) : null,
        st.search?.total ? h("p", { class: "small mid num" }, t.searchCount(st.search.n, st.search.total)) : null,
        filled ? moveBox(slot) : null,
        h("div", { class: "actions", "data-act": slot }, file, ...slotActions(slot, st, filled, input, () => file.click()))),
      st.ask ? manageMenu(slot, st.ask, () => file.click()) : null);
    return card;
  }

  // The video editor (video-edit.ts): from the video tile's Düzenle and the step card's Kare seç. It edits the video in
  // this tab, the one uploaded or the one waiting on "Yönet" (too long or too big).
  let editing: { close(): void } | null = null;
  const editFile = () => video ?? state.video.ask?.file;
  function editVideo() {
    const file = editFile();
    if (!file || editing) return;
    const was = document.activeElement, back = was ? routineFocus(was) : null; // Düzenle or Kare seç, redrawn meanwhile
    editing = videoEditor(file, {
      analyze, maxSeconds: ctx.limits.video.max_seconds, canClip: canClip(),
      filled: (slot) => !!ctx.capture?.inputs[slot] || !!state[slot].busy,
      use: (picks) => { auto = true; for (const p of picks) if (!state[p.slot].busy) upload(p.slot, p.file); }, // the steps follow what is still missing
      extra: (f) => addExtras([f]),
      trim: (from, to) => uploadPart(file, from, to),
      spent: (slots) => slots.forEach((s) => tried.set(s, file)),
      closed: () => {
        editing = null;
        render();
        if (back) screen?.querySelector<HTMLElement>(back)?.focus();
      },
    });
  }
  // "Bu bölümü yükle": the kept part recorded in the browser, then uploaded as the video, as "Kırp ve yükle" does.
  function uploadPart(file: File, from: number, to: number) {
    const { max_bytes: maxBytes, max_seconds: maxSec } = ctx.limits.video;
    const progress = (done: number) => {
      const w = state.video.work;
      if (w && Math.floor(done) !== w.done) { w.done = Math.floor(done); render(); }
    };
    accept({ mode: "clip", total: Math.round(to - from),
      run: () => clipVideo(file, videoFix(to - from, maxSec).seconds, maxBytes, progress, from).catch(() => Promise.reject(new ApiError("clip", t.clipFailed))) }, "video");
  }

  // A frame from the video already in can fill this slot: empty, refused, or with a warning, and not searched in vain.
  // The step card's "Kare seç" opens the editor, where a frame can be picked by hand, so a search in vain does not hide
  // it there (main-rev2 on #475); it hides only the tile's automatic "Videodan kare seç".
  const frameOffer = (slot: Slot, filled: boolean, byHand = false) => !!video && frameWanted(slot, filled, warningsFor(ctx.capture?.qc ?? null, slot).map((w) => w.code),
    filled && hasError(ctx.capture!.qc, slot), !byHand && tried.get(slot) === video);

  // Empty: choose, take or pull from the video. Asked: the fix or Vazgeç. Filled: type and size, Değiştir, Kaldır.
  function slotActions(slot: Slot, st: SlotState, filled: boolean, input: Capture["inputs"][Slot], choose: () => void) {
    const isVideo = slot === "video";
    const kind = slotActionKinds(st, filled);
    if (kind === "retry") return [h("button", { class: "btn btn-small", "data-key": `${slot}:retry`, onclick: st.retry! }, t.tryAgain),
      h("button", { class: "link", "data-key": `${slot}:remove`, onclick: () => { set(slot, {}); render(); } }, t.remove)];
    const edit = isVideo && editFile() ? h("button", { class: "btn btn-small", "data-key": "video:edit", onclick: editVideo }, t.videoEdit.edit) : null;
    if (kind === "ask") return [edit, h("button", { class: "btn btn-small", "aria-haspopup": "menu", "aria-expanded": String(menuOpen === slot),
      "data-menu": slot, onclick: () => {
        menuOpen = menuOpen === slot ? null : slot;
        render();
        screen?.querySelector<HTMLElement>(".menu:not([hidden]) [role=menuitem]")?.focus();
      } }, t.manage)];
    if (kind === "failed") return [h("button", { class: "btn btn-small", "data-key": `${slot}:chooseOther`, onclick: choose }, isVideo ? t.chooseOtherVideo : t.chooseOther),
      h("button", { class: "link", "data-key": `${slot}:remove`, onclick: () => clear(slot) }, t.remove)];
    if (kind === "search") return [h("button", { class: "link", "data-key": `${slot}:cancel`, onclick: () => { set(slot, {}); render(); } }, t.cancel)];
    if (kind === "none") return [];
    const frame = frameOffer(slot, filled)
      ? h("button", { class: "btn btn-small btn-frame", "data-key": `${slot}:frame`, onclick: () => takeFrame(slot as PhotoSlot, video!) }, svgIcon(FILM, "0 0 16 16"), t.fromVideo) : null;
    const cam = !isVideo && cameraAvailable()
      ? h("button", { class: "btn btn-small btn-cam", "data-cam": slot, onclick: () => openCamera(slot as PhotoSlot) }, svgIcon(CAM, "0 0 16 16"), t.takePhoto) : null;
    // Choose and take side by side (design #269): two equal buttons in one row.
    if (kind === "empty") return [h("span", { class: "pair" }, h("button", { class: "btn btn-small btn-cam", "data-key": `${slot}:pick`, onclick: choose },
      svgIcon(FILE, "0 0 16 16"), isVideo ? t.pickVideo : t.pick), cam), frame];
    return [edit, input ? h("span", { class: "tiny muted" }, fileMeta(input)) : null, h("span", { class: "grow" }),
      h("button", { class: "link", "data-key": `${slot}:replace`, onclick: choose }, t.replace),
      h("button", { class: "link", "data-key": `${slot}:remove`, onclick: () => clear(slot) }, t.remove), frame];
  }

  // "Kaldır" everywhere (filled, failed, the "Yönet" menu): a photo already on the server is deleted there too,
  // or it comes back in the tile (main-rev2 on #221); otherwise only the tile's state goes.
  function clear(slot: Slot) {
    if (removeKind(!!ctx.capture?.inputs[slot]) === "local") { set(slot, {}); render(); return; }
    run(slot, t.checking, async () => {
      remember(slot, null);
      return api.removeInput(ctx.capture!.id, slot);
    }, t.netLostRemoveText); // Kaldır lost mid-flight: the file is still on the server, not "could not upload" (DK K)
  }

  // A video being compressed or clipped: a bar and "6 / 15 sn · Bu sekmeyi açık tutun." (#199).
  function workLines(w: Work) {
    const v = workView(w);
    return [h("div", { class: "meter" }, h("i", { style: `width:${v.share * 100}%` })), h("p", { class: "tiny muted num" }, v.line!)];
  }

  // "Yönet" (#183): the fix, another file, or remove; Esc or a click outside closes it, focus back on the button.
  function manageMenu(slot: Slot, ask: Ask, choose: () => void) {
    const item = (icon: string, title: string, note: string, act: () => void) => h("button", { role: "menuitem", onclick: () => {
      menuOpen = null;
      menu.hidden = true; // no render here: the file input must stay in the page for its change event
      act();
    } }, svgIcon(icon), h("span", {}, title), note ? h("small", {}, note) : null);
    const v = ask.view;
    const menu = h("div", { class: "menu", role: "menu", hidden: menuOpen !== slot },
      h("span", { class: "menu-head" }, v.head),
      item(v.action === t.clip ? MENU.clip : MENU.shrink, v.action, v.note, () => accept(ask, slot)), // only clipping cuts
      item(MENU.other, v.other, t.chooseOtherNote, choose),
      item(MENU.remove, t.remove, t.removeNote, () => clear(slot)));
    return menu;
  }
  const closeMenu = (focus: boolean) => {
    if (!menuOpen) return;
    const slot = menuOpen;
    menuOpen = null;
    render();
    if (focus) screen?.querySelector<HTMLElement>(`[data-menu="${slot}"]`)?.focus();
  };
  const onKey = (e: KeyboardEvent) => {
    if (!screen?.isConnected) return document.removeEventListener("keydown", onKey);
    if (camSheet || editing) return; // the sheet over this screen has the keys (Esc is its Vazgeç)
    if (e.key === "Escape" && (reading || (drop && drop !== "busy"))) return cancelPlace(); // Escape cancels a placement
    if (e.key === "Escape") return closeMenu(true);
    const items = [...(screen.querySelectorAll<HTMLElement>(".menu:not([hidden]) [role=menuitem]"))];
    const i = items.indexOf(e.target as HTMLElement);
    if (i < 0 || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    items[menuStep(i, items.length, e.key)]!.focus();
  };
  const onClick = (e: MouseEvent) => {
    if (!screen?.isConnected) return document.removeEventListener("click", onClick);
    const el = e.target as HTMLElement;
    if (!el.closest(".menu, [data-menu]")) closeMenu(false);
  };
  const onDrag = (e: DragEvent) => {
    if (!screen?.isConnected || !e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault(); // a drop beside the strip must not open the photo in the tab (main-rev2 on #222)
    clearTimeout(dragEnd);
    dragEnd = window.setTimeout(endDrag, 200); // the drag left or ended
    if (!dragging) { dragging = true; render(); }
  };
  // Ends the dark strip once, so a later render cannot take the focus off the placement box.
  function endDrag() { clearTimeout(dragEnd); if (dragging && screen?.isConnected) { dragging = false; render(); } }
  const onDrop = (e: DragEvent) => { if (screen?.isConnected && e.dataTransfer?.types.includes("Files")) { e.preventDefault(); endDrag(); } };
  document.addEventListener("dragover", onDrag);
  document.addEventListener("drop", onDrop);
  document.addEventListener("keydown", onKey);
  document.addEventListener("click", onClick);

  // The frame picker sits under its tile's row (#196 in the page): the other tiles stay where they are; on a phone,
  // where tiles are rows, it comes right after its tile.
  const pickers = (slots: readonly Slot[]) => slots.filter((s) => state[s].frames).map((s) => {
    const box = frameBox(s as PhotoSlot, state[s]);
    box.style.setProperty("--o", String(2 * SLOTS.indexOf(s) + 1));
    return box;
  });

  async function start() {
    starting = true;
    topError = "";
    render();
    const result = await startOutcome(ctx.capture!.id, api);
    if (closed) return;
    if (result.kind === "job") return ctx.startJob(result.job);
    if (result.kind === "gone") return ctx.gone?.();
    topError = result.message; // the button works again: a failed start never leaves it locked
    starting = false;
    render();
  }

  // Extras go one request each, in the same queue as the slots, so each answer is the newest capture and the new
  // extra is the last one no tile holds. QC is matched by the server id (docs/API.md, #265), never the local order.
  function extraCall(key: string, call: (x: Extra) => Promise<Capture | null>) {
    queue = queue.then(async () => {
      const x = extras.find((e) => e.key === key);
      if (closed || !x) return;
      try {
        const c = await call(x);
        if (closed || !c) return;
        ctx.setCapture(c);
        topError = ""; // DK Q, as for the slots
        extras = applyCapture(extras, c);
        for (const k of [...extraPics.keys()]) if (!extras.some((e) => e.key === k)) { URL.revokeObjectURL(extraPics.get(k)!); extraPics.delete(k); } // gone on the server
      } catch (e) {
        if (closed) return;
        // Unlike a slot, a 404 here can mean just this extra is gone (another tab removed it): ask before
        // calling the capture itself gone, or its photos would stay on the server past "Verilerimi sil" (#425 review).
        if (e instanceof ApiError && e.code === "not_found" && ctx.gone) {
          const outcome = await extraGoneOutcome(ctx.capture!.id, api);
          if (closed) return;
          if (outcome.kind === "gone") return ctx.gone();
          if (outcome.kind === "capture") { ctx.setCapture(outcome.capture); extras = applyCapture(extras, outcome.capture); render(); return; }
          // unknown: fall through to the usual top line
        }
        topError = e instanceof ApiError ? e.message : t.netLostText;
        if (!x.id) dropExtra(key); // an add that failed leaves nothing on the server
      }
      render();
    });
  }
  function dropExtra(key: string) {
    extras = extras.filter((x) => x.key !== key);
    if (extraPics.has(key)) URL.revokeObjectURL(extraPics.get(key)!);
    extraPics.delete(key);
    heicExtras.delete(key);
  }
  function addExtras(files: File[]) {
    for (const file of files) void addOneExtra(file);
  }
  // Checked like a slot photo (DK P): the wrong type is refused, a big one is shrunk first; "front" only picks the
  // photo branch of checkFile, extras are never video.
  async function addOneExtra(file: File) {
    const check = checkFile(file, "front", ctx.limits, null);
    if (check.kind === "wrong_type") {
      topError = t.wrongType(ctx.limits.photo.types.map((x) => x.split("/")[1].toUpperCase()).join(", "));
      render();
      return;
    }
    const picked = check.kind === "photo_too_big" ? await compressPhoto(file, ctx.limits.photo.max_bytes).catch(() => file) : file;
    if (closed) return;
    const key = `x${extraKeys++}`;
    if (!isHeic(picked)) extraPics.set(key, URL.createObjectURL(picked));
    else { // decoded first, like the slots (#811)
      heicExtras.set(key, "decoding");
      heicPreview(picked).then((jpeg) => {
        if (closed || !extras.some((e) => e.key === key)) return;
        extraPics.set(key, URL.createObjectURL(jpeg));
        heicExtras.delete(key);
        render();
      }, () => { if (!closed && heicExtras.has(key)) { heicExtras.set(key, "failed"); render(); } });
    }
    extras.push({ key, file: picked, state: "uploading", progress: 0 }); // "Yükleniyor %n", then "Açı ölçülüyor" until QC answers
    extraCall(key, async (x) => {
      const c = await extrasApi()!.add(picked, (done) => { Object.assign(x, extraUpState(done)); redrawSoon(); });
      x.id = newExtraId(c, extras.map((e) => e.id)) ?? undefined;
      if (!extras.includes(x) && x.id) return extrasApi()!.remove(x.id); // removed while it went up
      return c;
    });
    render();
  }
  function removeExtra(key: string) {
    const x = extras.find((e) => e.key === key);
    if (!x) return;
    focusAt = ".slot.add .pose"; // this tile and its Kaldır go
    screen?.querySelector<HTMLElement>(focusAt)?.focus({ preventScroll: true });
    if (x.id) { const id = x.id; extraCall(key, () => extrasApi()!.remove(id)); } // the answer drops the tile
    else { dropExtra(key); render(); } // not on the server yet: its add finds no tile and sends nothing
  }

  const photoAccept = () => [...ctx.limits.photo.types, ".heic", ".heif"].join(",");
  const fileInput = (accept: string, slot: Slot, pick?: Slot) => h("input", { type: "file", hidden: true, accept, ...(pick ? { "data-pick": pick } : {}),
    onchange: (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) picked(slot, f); } }) as HTMLInputElement;
  const videoInput = () => fileInput(ctx.limits.video.types.join(","), "video");

  // Step by step (drafts/upload.html, MC 6 Dec), the default view: one photo at a time, the three required ones and then
  // the two profiles (optional, but asked for plainly), then a ready card.
  // "Teker teker bak" shows the tiles. Unless the person picks a step, the step follows the first photo still missing.
  let view: "guide" | "list" = "guide";
  let chosen = 0, auto = true, more = false, redo: Slot | null = null;
  let hold: number | null = null, holdTimer = 0, shown = -1; // a step kept a moment after its photo came in
  let wasDone: boolean[] | null = null;
  const skipped = new Set<Slot>(); // profiles the person chose not to take (Atla)
  let moveKey = "", moveTok = 0;
  const quiet = (st: SlotState) => Object.values(st).every((v) => v === undefined); // nothing under way, asked or said

  function goTo(step: number, again: Slot | null = null) {
    clearTimeout(holdTimer);
    hold = null;
    chosen = step;
    auto = false;
    more = false;
    redo = again;
    render();
  }
  // Atla: a profile skipped is not asked for again; the steps go on by themselves.
  function skip(slot: Slot) {
    clearTimeout(holdTimer);
    hold = null;
    skipped.add(slot);
    auto = true;
    redo = null;
    render();
  }
  function showView(next: "guide" | "list") {
    view = next;
    if (next === "guide") auto = true;
    render();
    scrollTo({ top: 0 });
  }

  // A photo that just came in moves the steps on once, after a moment with its tick in view.
  function follow(done: boolean[]) {
    done.forEach((d, i) => {
      // On the ready card nothing moves: a profile added under "Daha fazlasını ekle" keeps that section open (main-rev1).
      if (!d || wasDone?.[i] !== false || view !== "guide" || shown === STEPS.length) return;
      if (i === shown) hold = i;
      clearTimeout(holdTimer);
      holdTimer = window.setTimeout(() => { hold = null; auto = true; more = false; redo = null; render(); }, 650);
    });
    wasDone = done;
  }

  // The tips card's lines and the photo limits, a hover, focus or tap away. The pop hangs under its "?" wherever the
  // title ends, and slides back only as far as the row's edge needs.
  function helpPop() {
    const place = () => {
      const row = el.parentElement, pop = el.querySelector<HTMLElement>(".pop");
      if (!row || !pop) return;
      const x = el.getBoundingClientRect().left - row.getBoundingClientRect().left - 12;
      el.style.setProperty("--pop-x", `${Math.max(0, Math.min(x, row.clientWidth - pop.offsetWidth))}px`);
    };
    const el = h("span", { class: "help", onpointerenter: place, onfocusin: place },
      h("button", { type: "button", "aria-label": t.guided.help }, "?"),
      h("span", { class: "pop", role: "tooltip" }, h("b", {}, t.tipsTitle),
        h("ul", {}, ...t.tips.map((tip, i) => h("li", {}, tipIcon(i), h("span", {}, tip)))),
        h("span", { class: "lim" }, helpLimits(ctx.limits))));
    return el;
  }

  // A step's picture: the photo once there is one, else the pose to take, drawn as the tiles draw it.
  function stepPicture(slot: Slot): Node {
    const preview = previews.get(slot);
    if (preview) return h("img", { class: "photo", src: preview, alt: "", onerror: (e) => unreadable(slot, e.target as HTMLImageElement) });
    if (heicSlots.has(slot)) return poseSilhouette(YAW[slot], heicSlots.get(slot) === "failed");
    return stills ? h("img", { class: "face", src: stills[YAW[slot]!]!, alt: "" }) : poseSilhouette(YAW[slot], noStills);
  }

  // The slot's own handling in the step card: the tile's status, messages, offers and menu, taken from slotCard so both
  // views say the same. The card has its own title, hint, add buttons and frame button, so the tile's go.
  function stepManage(slot: Slot, done: boolean) {
    if (!ctx.capture?.inputs[slot] && quiet(state[slot])) return null;
    const tile = slotCard(slot), meta = tile.querySelector<HTMLElement>(".meta")!;
    meta.querySelectorAll(":scope > .name > .h3, :scope > p.small.muted, .btn-frame, .actions > .pair").forEach((el) => el.remove());
    if (done && redo !== slot) meta.querySelector(`[data-key="${slot}:replace"]`)?.remove(); // Değiştir is the card's own button
    const actions = meta.querySelector<HTMLElement>(".actions")!;
    actions.hidden = ![...actions.children].some((el) => el.tagName !== "INPUT"); // its file input stays for Değiştir
    return h("div", { class: "slot g-manage" }, meta, tile.querySelector(".menu"));
  }

  const backButton = (step: number) => step > 0
    ? h("button", { type: "button", class: "btn btn-quiet g-back", "data-key": "g:back", onclick: () => goTo(step - 1) }, lineIcon(BACK, "1.8"), t.guided.back) : null;

  // One photo: its picture, title and help, its handling, and the ways to add it, or Sonraki once it is in. A profile
  // says why it is asked for, and offers Atla and Modeli oluştur under its buttons.
  function stepCard(i: number, steps: StepState[], canStart: boolean) {
    const slot = STEPS[i]!, st = state[slot], { done, required } = steps[i]!;
    const look = slotLook(ctx.capture, slot, !!st.busy);
    const busy = look === "busy" || !!st.search || !!st.frames;
    const kind = stepActions(done, redo === slot, frameOffer(slot, look !== "empty" && look !== "busy", true));
    const open = kind !== "next" && !busy, live = !!cam && open; // the camera shows only where a photo is wanted
    cam?.aim(live ? slot : null);
    const photo = fileInput(photoAccept(), slot, slot), clip = videoInput();
    const noCamera = !cameraAvailable() || camRefused;
    return h("section", { class: "g-card", "data-slot": slot },
      live ? h("div", { class: "g-pose cam" }, cam!.finder)
        : h("div", { class: "g-pose" }, stepPicture(slot), look === "ok" ? h("span", { class: "chip okc" }, statusIcon("ok"), t.ok) : null),
      h("div", { class: "g-body" },
        h("span", { class: "kicker" }, t.guided.step(i + 1, STEPS.length), required ? "" : ` · ${t.guided.optional}`),
        h("div", { class: "g-title" }, h("h1", { class: "h1", tabindex: "-1", "data-head": slot }, t.guided.titles[slot]!), helpPop()),
        h("p", { class: "lead" }, live ? t.capGuides[slot]! : slotText[slot].hint),
        required || live ? null : h("p", { class: "g-why" }, t.guided.profileWhy),
        live ? cam!.hint : null,
        noCamera && open ? h("p", { class: "g-msg" }, t.guided.camDenied) : null,
        live ? null : stepManage(slot, done),
        open && !live && !noCamera ? h("p", { class: "g-ask" }, t.guided.askCam) : null),
      st.frames ? frameBox(slot, st) : null,
      h("div", { class: "g-actions" }, backButton(i), ...(live ? liveActions(slot, photo) : stepButtons(i, steps, kind, busy, photo, clip)), photo, clip),
      open && !live && required ? h("p", { class: "small muted g-vhint" }, t.guided.videoHint) : null,
      required ? null : h("div", { class: "g-skiprow" },
        done ? null : h("button", { type: "button", class: "btn btn-quiet", "data-key": "g:skip", onclick: () => skip(slot) }, t.guided.skip),
        h("button", { type: "button", class: "btn g-go", "data-key": "g:start", disabled: !canStart, onclick: start }, starting ? t.checking : t.start, lineIcon(ARROW, "1.8"))));
  }

  // The card's buttons: Sonraki and Değiştir once the photo is in, else Kamerayı aç (only where there is a camera),
  // Klasörden seç and Videodan al, or Videodan al and Kare seç joined.
  function stepButtons(i: number, steps: StepState[], kind: ReturnType<typeof stepActions>, busy: boolean, photo: HTMLInputElement, clip: HTMLInputElement) {
    const slot = STEPS[i]!;
    const add = (key: string, icon: SVGElement | null, text: string, act: () => void, label?: string) =>
      h("button", { type: "button", class: "btn", "data-key": key, disabled: busy, onclick: act, ...(label ? { "aria-label": label } : {}) }, icon, text);
    if (kind === "next") return [h("button", { type: "button", class: "btn btn-primary", "data-key": "g:next", onclick: () => goTo(nextStep(steps)) }, t.guided.next, lineIcon(ARROW, "1.8")),
      h("button", { type: "button", class: "btn", "data-key": "g:redo", onclick: () => goTo(i, slot) }, lineIcon(CAM, "1.6", false), t.replace)];
    const fromVideo = add("g:video", lineIcon(FILM, "1.6", false), t.guided.video, () => clip.click());
    return [cameraAvailable() ? h("button", { type: "button", class: "btn btn-primary", "data-cam": slot, disabled: busy, onclick: openCardCamera }, lineIcon(CAM, "1.6", false), t.guided.openCam) : null,
      add("g:file", lineIcon(FILE, "1.6", false), t.guided.fromFolder, () => photo.click()),
      kind === "addPair" ? h("span", { class: "g-vpair" }, fromVideo, add("g:frame", null, t.guided.frame, editVideo, t.fromVideo)) : fromVideo];
  }

  // The live card's buttons: Çek, Klasörden seç and Kamerayı kapat; with a shot under review, Kullan and Yeniden çek.
  // Kullan uploads it as if it were picked, and the camera goes on to the next photo wanted.
  function liveActions(slot: PhotoSlot, photo: HTMLInputElement) {
    const c = cam!;
    const acts = {
      shoot: () => c.shoot(), retake: () => c.retake(), file: () => photo.click(), cancel: () => {},
      use: () => { const f = c.use(); if (f) void picked(slot, f); },
      off: () => { closeCardCamera(); render(); },
    };
    return liveButtons("card", !!c.shot, true).map((k) => camButton(k, acts[k]));
  }

  // The photos in: their thumbnails (each goes back to its step), Modeli oluştur, and more photos on request.
  function readyCard(canStart: boolean, steps: StepState[]) {
    const n = STEPS.length, missing = profileMissing(steps);
    const thumb = (slot: Slot, i: number) => h("button", { type: "button", "data-key": `g:thumb${i}`, onclick: () => goTo(i) },
      stepPicture(slot), h("span", { class: "lbl" }, slotText[slot].label));
    return [h("section", { class: "g-card" },
      h("div", { class: "g-thumbs" }, ...STEPS.map(thumb)),
      h("div", { class: "g-body" }, h("div", { class: "g-title" }, h("h1", { class: "h1" }, t.guided.readyTitle)), h("p", { class: "lead" }, t.guided.readyLead),
        // Its own line, not topError: the DK Q clearing after each upload must never wipe it. It goes when both are in.
        missing ? h("p", { class: "g-why g-noprofile", "data-key": "g:noprofile" }, t.guided.noProfile[missing]) : null),
      h("div", { class: "g-actions" }, backButton(n),
        h("button", { type: "button", class: "btn btn-primary", "data-key": "g:start", disabled: !canStart, onclick: start }, starting ? t.checking : t.start, lineIcon(ARROW, "1.8")),
        more ? null : h("button", { type: "button", class: "btn", "data-key": "g:more", onclick: () => { more = true; render(); } }, lineIcon(PLUS, "2"), t.guided.more))),
    more ? h("div", { class: "g-more" }, optionalGroup()) : null];
  }

  // A profile's pill has a quieter number ring; a skipped one is greyed until its photo comes in.
  const pillClass = ({ done, required, skipped }: StepState) => [done ? "done" : "", required ? "" : "opt", skipped && !done ? "skipped" : ""].filter(Boolean).join(" ");
  function guideScreen(step: number, steps: StepState[], canStart: boolean) {
    const n = STEPS.length;
    const pills = h("ol", { class: "g-steps still" }, ...STEPS.map((s, i) => h("li", {},
      h("button", { type: "button", class: pillClass(steps[i]!), "aria-current": i === step ? "step" : false, "data-key": `g:step${i}`, onclick: () => goTo(i) },
        h("span", { class: "n" }, steps[i]!.done ? lineIcon(CHECK, "2.2") : String(i + 1)), h("span", {}, slotText[s].label)))));
    return h("div", { class: "upload guided v-guide" }, h("section", { class: `guide${more && step === n ? " wide" : ""}` },
      h("div", { class: "g-steps-wrap" }, pills),
      h("div", { class: "g-main" },
        topError ? h("p", { class: "notice", role: "status" }, topError) : null,
        ...warningList(warningsFor(ctx.capture?.qc ?? null, null)),
        ...(step === n ? readyCard(canStart, steps) : [stepCard(step, steps, canStart)]),
        h("p", { class: "g-alt" }, h("button", { type: "button", class: "link", "data-key": "g:list", onclick: () => showView("list") }, t.guided.oneByOne)))));
  }

  // The grey band sits on the current pill. Each render draws new pills, so it starts where the old ones had it and slides
  // from there; with none current (the ready card) it narrows away where it was.
  type Band = { x: number; w: number };
  function band(): Band | null {
    const ol = root.querySelector<HTMLElement>(".g-steps");
    if (!ol) return null;
    const s = getComputedStyle(ol);
    return { x: parseFloat(s.getPropertyValue("--gx")) || 0, w: parseFloat(s.getPropertyValue("--gw")) || 0 };
  }
  function glide(from: Band | null) {
    const ol = screen?.querySelector<HTMLElement>(".g-steps");
    if (!ol) return;
    ol.querySelectorAll<HTMLElement>("button").forEach((b) => b.style.setProperty("--px", `${b.parentElement!.offsetLeft}px`));
    const on = ol.querySelector<HTMLElement>("[aria-current]");
    const to = on ? { x: on.parentElement!.offsetLeft, w: on.offsetWidth } : { x: from?.x ?? 0, w: 0 };
    const put = (b: Band) => { ol.style.setProperty("--gx", `${b.x}px`); ol.style.setProperty("--gw", `${b.w}px`); };
    put(from ?? to);
    getComputedStyle(ol).getPropertyValue("--gx"); // the start is drawn before the band moves
    ol.classList.remove("still");
    put(to);
  }
  const onResize = () => glide(band());
  window.addEventListener("resize", onResize);

  // A step, the ready card or the view changing is one soft move (startViewTransition): each part keeps its own name and
  // slides or fades in place. Redraws inside one state (an upload's progress) stay instant, and a later redraw wins over
  // a move that has not drawn yet. A tab that draws no frames would hold the move: after 400 ms it simply applies.
  function swap(key: string, draw: () => void) {
    const tok = ++moveTok;
    let did = false;
    const run = () => { if (did || tok !== moveTok || closed) return; did = true; draw(); };
    // An open sheet would blink in a page-wide snapshot.
    const move = !!moveKey && key !== moveKey && typeof document.startViewTransition === "function" && !document.hidden && !calm
      && !camSheet && !reading && !drop && !document.querySelector("dialog[open]");
    const change = move && moveKey.split("|")[0] !== key.split("|")[0]; // steps and tiles: out fast, then each part rises in
    moveKey = key;
    if (!move) return run();
    const html = document.documentElement, clean = () => html.classList.remove("vt-up", "vt-view");
    html.classList.add("vt-up", ...(change ? ["vt-view"] : []));
    document.startViewTransition(run).finished.then(clean, clean);
    setTimeout(run, 400);
  }

  // İsteğe bağlı is one grid (#331): the profiles, each extra photo, then the add tile. The video sits beside the three.
  function optionalGroup() {
    const optional = SLOTS.filter((s) => !REQUIRED_SLOTS.includes(s) && s !== "video");
    return h("section", { class: "group" }, ...optionalHead(extras.length),
      h("div", { class: "slots" }, ...optional.map((s) => slotCard(s)), ...pickers(optional),
        ...(extrasApi() ? extraTiles(extras, extraPics, heicExtras, photoAccept(), { add: addExtras, remove: removeExtra, unreadable: extraUnreadable },
          (open) => h("button", { class: "btn btn-small btn-cam", "data-key": "extra:pick", onclick: open }, svgIcon(FILE, "0 0 16 16"), t.pick),
          cameraAvailable() ? h("button", { class: "btn btn-small btn-cam", "data-cam": "extra", onclick: () => openCamera("extra") }, svgIcon(CAM, "0 0 16 16"), t.takePhoto) : null) : [])),
      ...optionalFoot());
  }

  // The other way in, beside the three (drafts/upload.html): YA DA, then a dark card to choose a video. Once one is
  // chosen, the video's own tile stands there, as large as the three.
  function orVideo() {
    const sep = h("div", { class: "or-sep", "aria-hidden": "true", style: "--o:6" }, h("span", {}, t.guided.or));
    return [sep, !ctx.capture?.inputs.video && quiet(state.video) ? videoCard() : slotCard("video", false)];
  }
  function videoCard() {
    const input = videoInput();
    const card = h("article", { class: "slot add vcard", style: "--o:7",
      ondragover: (e) => { e.preventDefault(); card.classList.add("over"); },
      ondragleave: () => card.classList.remove("over"),
      ondrop: (e) => {
        e.preventDefault();
        card.classList.remove("over");
        const f = (e as DragEvent).dataTransfer?.files?.[0];
        if (f) picked("video", f);
      } },
      h("button", { type: "button", class: "pose", "aria-label": t.guided.video, onclick: () => input.click() }, h("span", { class: "plus" }, lineIcon(FILM, "1.6", false))),
      h("div", { class: "meta" }, h("div", { class: "name" }, h("h3", { class: "h3" }, t.guided.video)),
        h("p", { class: "small muted" }, t.guided.videoCard),
        h("div", { class: "actions" }, h("button", { class: "btn btn-small btn-cam", "data-key": "video:pick", onclick: () => input.click() }, svgIcon(FILM, "0 0 16 16"), t.pickVideo), input)));
    return card;
  }

  // "Teker teker bak": the tiles as before, with the way back to the steps first and the help beside the title.
  function tilesScreen(canStart: boolean) {
    const c = ctx.capture;
    return h("div", { class: "upload guided" },
      h("section", { class: "intro" },
        h("button", { type: "button", class: "btn btn-small to-guide", "data-key": "g:guide", onclick: () => showView("guide") }, lineIcon(BACK, "1.8"), t.guided.stepByStep),
        h("div", { class: "t-row" }, h("h1", { class: "h1" }, t.uploadTitle), helpPop()),
        h("p", { class: "lead" }, t.uploadLead),
        topError ? h("p", { class: "notice", role: "status" }, topError) : null,
        ...warningList(warningsFor(c?.qc ?? null, null)),
        dropBox()),
      h("div", {},
        h("section", { class: "group" }, h("p", { class: "kicker" }, t.required),
          h("div", { class: "slots req" }, ...REQUIRED_SLOTS.map((s) => slotCard(s)), ...orVideo(), ...pickers(REQUIRED_SLOTS))),
        optionalGroup()),
      h("footer", { class: "actionbar" }, h("div", { class: "in" },
        h("div", { class: "state" }, h("span", { class: "h3" }, barText(c))),
        h("button", { class: "btn btn-primary", "data-key": "start", disabled: !canStart, onclick: start }, starting ? t.checking : t.start))));
  }

  // The control that had the focus can go with a redraw (Kullan, Kaldır): it goes here instead, until the person moves.
  let focusAt: string | null = null;
  function render() {
    if (closed) return;
    const was = document.activeElement;
    if (focusAt && was && root.contains(was) && !was.matches(focusAt)) focusAt = null;
    if (!focusAt && was instanceof HTMLElement && root.contains(was)) focusAt = routineFocus(was);
    const c = ctx.capture;
    // An extra still going up (or waiting its turn) holds "Modeli oluştur" too: the job must get every photo shown (DK G).
    const busy = SLOTS.some((s) => state[s].busy) || extras.some((e) => e.state === "uploading");
    const canStart = !!c?.ready && !busy && !starting && !retryPending(SLOTS.map((s) => state[s]));
    const steps = STEPS.map((s) => ({ done: stepDone(slotLook(c, s, !!state[s].busy)), required: REQUIRED_SLOTS.includes(s), skipped: skipped.has(s) }));
    follow(steps.map((x) => x.done));
    const step = guideStep(steps, hold ?? (auto ? null : chosen));
    if (view === "guide") shown = step;
    if (view !== "guide" || step === STEPS.length) closeCardCamera(); // the camera goes off on the ready card and the tiles
    const next = view === "guide" ? guideScreen(step, steps, canStart) : tilesScreen(canStart);
    const camKey = cam && next.contains(cam.finder) ? (cam.shot ? "shot" : "cam") : "still"; // opening it and a shot move softly
    swap(view === "guide" ? `guide|${step}|${more}|${camKey}` : "list", () => {
      const from = band();
      root.replaceChildren(topbar("photos", ctx.wipe), screen = next);
      cam?.resume(); // the finder moved into the new tree, which pauses its video
      glide(from);
      syncSheet();
      const now = document.activeElement; // an open sheet keeps its own focus
      if (focusAt && (!now || now === document.body)) root.querySelector<HTMLElement>(focusAt)?.focus({ preventScroll: true });
    });
  }

  // When the connection comes back, each slot that lost its upload tries once by itself.
  const online = () => {
    if (!screen?.isConnected) return window.removeEventListener("online", online);
    for (const slot of SLOTS) state[slot].retry?.();
  };
  window.addEventListener("online", online);
  render();
  for (const [slot, file] of Object.entries(ctx.shots ?? {})) void picked(slot as Slot, file);
  // The video tile's head turns about eight frames a second. Still with reduced motion.
  let turnTimer = 0;
  void import("./demo-stills").then((m) => m.demoStills([...new Set([0, 45, -45, 90, -90, ...TURN])])).catch(() => null).then((r) => {
    if (closed || !screen?.isConnected) return;
    if (!r) { noStills = true; render(); return; }
    stills = r;
    render();
    if (calm) return;
    turnTimer = window.setInterval(() => {
      turn = turnNext(...turn);
      const img = screen?.querySelector<HTMLImageElement>("img[data-turn]");
      if (img) img.src = stills![TURN[turn[0]]!]!;
    }, 125);
  }, () => {});
  return () => {
    closed = true;
    closeCardCamera();
    camSheet?.close();
    editing?.close();
    clearInterval(turnTimer);
    clearTimeout(holdTimer);
    window.removeEventListener("resize", onResize);
    window.removeEventListener("online", online);
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("click", onClick);
    document.removeEventListener("dragover", onDrag);
    document.removeEventListener("drop", onDrop);
    clearTimeout(dragEnd);
    reading = null;
    placeDlg?.remove(); // the screen goes: so does a placement sheet over it
    freeThumbs();
    for (const slot of SLOTS) set(slot, {}); // frees the frame strips
    previews.forEach((url) => URL.revokeObjectURL(url));
    extraPics.forEach((url) => URL.revokeObjectURL(url));
  };
}
