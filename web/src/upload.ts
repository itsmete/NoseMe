// Upload screen (F1, F2): three required photo slots with pose drawings, optional profiles and video,
// QC warnings per slot, compress or clip before upload, start the job. docs/API.md 3.1 to 3.3.
import { analyzePhoto, type Analysis } from "./analysis/analyze";
import { frameAngle, frameTimes, frameWanted, nearestFrame, readableFrames, retryable, retryPending, videoFrames } from "./analysis/assist";
import { placeDrops, type DropPlan } from "./analysis/drop";
import type { PhotoSlot } from "./analysis/pose";
import { applyMove, suggestMove, type Suggestion } from "./analysis/relocate";
import { api, ApiError } from "./api";
import { cameraAvailable, cameraBox } from "./webcam";
import { h, poseIcon } from "./dom";
import { canClip, checkFile, clipVideo, compressPhoto, fileType, videoFix, videoSeconds } from "./media";
import { hasError, warningsFor } from "./qc";
import { startOutcome } from "./start";
import { slotText, t } from "./strings";
import type { Capture, Job, Limits, QcWarning, Slot } from "./types";
import { REQUIRED_SLOTS, SLOTS } from "./types";

const YAW: Record<Slot, number | null> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90, video: null };
const MB = 1024 * 1024;

interface Ask { file: File; text: string; action: string; busy: string; run: () => Promise<File> }
interface Frame { url: string; file: File; yaw: number }
interface SlotState { busy?: string; error?: string; lost?: boolean; ask?: Ask; retry?: () => void; frames?: { list: Frame[]; pick: number } }

export interface UploadCtx {
  limits: Limits;
  capture: Capture | null;
  setCapture(c: Capture | null): void;
  startJob(job: Job): void;
  /** Asks, deletes the person's data on the server, and returns to an empty upload screen. */
  wipe(): void;
  notice?: string;
  /** Replaced in tests; the default measures the head angle in the browser. */
  analyze?: typeof analyzePhoto;
}

export function uploadScreen(root: HTMLElement, ctx: UploadCtx) {
  const state = Object.fromEntries(SLOTS.map((s) => [s, {}])) as Record<Slot, SlotState>;
  const previews = new Map<Slot, string>();
  // Files and measured slots live only in this tab's memory: after a reload there is nothing to suggest.
  const files = new Map<Slot, File>();
  const measured = new Map<Slot, PhotoSlot | null>();
  const analyze = ctx.analyze ?? analyzePhoto;
  let screen: HTMLElement | undefined;
  let camera: { slot: PhotoSlot; box: HTMLElement } | null = null; // one at a time, kept across renders
  let video: File | undefined; // kept to offer frames from it; it is uploaded unchanged
  let drop: { files: File[]; plan: DropPlan } | "busy" | null = null;
  let queue = Promise.resolve();
  let starting = false;
  let topError = ctx.notice ?? "";

  const setPreview = (slot: Slot, file: File | null) => {
    const old = previews.get(slot);
    if (old) URL.revokeObjectURL(old);
    if (file && slot !== "video") previews.set(slot, URL.createObjectURL(file));
    else previews.delete(slot);
  };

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
      ctx.setCapture(await api.upload((await capture()).id, slot, file, file.name));
      remember(slot, file);
    };
    run(suggestion.from, t.moving, () => applyMove(suggestion, {
      file: (slot) => files.get(slot),
      upload: put,
      remove: async (slot) => {
        ctx.setCapture(await api.removeInput(ctx.capture!.id, slot));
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
    return h("div", { class: "ask" }, h("p", {}, (s.swap ? t.swapAsk : t.moveAsk)(slotText[s.to].label)),
      h("button", { disabled: busy, onclick: () => move(s) }, s.swap ? t.swap : t.move),
      h("button", { class: "ghost", onclick: () => { measured.delete(slot); render(); } }, t.keep));
  }

  async function dropped(list: File[]) {
    if (!list.length || drop === "busy") return;
    drop = "busy";
    render();
    const items = [];
    for (const file of list) { // one by one: MediaPipe runs one image at a time
      const photo = ctx.limits.photo.types.includes(fileType(file));
      const hash = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
      const key = Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("");
      items.push({ key, photo, analysis: photo ? await analyze(file) : null });
    }
    if (!screen?.isConnected) return; // the job started meanwhile
    drop = { files: list, plan: placeDrops(items, (slot) => !ctx.capture?.inputs[slot] && !state[slot].busy) };
    render();
  }

  function dropBox() {
    const input = h("input", { type: "file", multiple: true, hidden: true, accept: [...ctx.limits.photo.types, ".heic", ".heif"].join(","),
      onchange: (e) => dropped([...((e.target as HTMLInputElement).files ?? [])]) }) as HTMLInputElement;
    const zone = h("div", { class: "ask",
      ondragover: (e) => e.preventDefault(),
      ondrop: (e) => { e.preventDefault(); dropped([...((e as DragEvent).dataTransfer?.files ?? [])]); } },
      h("p", {}, t.dropTitle), input, h("button", { class: "ghost", disabled: !!drop, onclick: () => input.click() }, t.pickMany));
    if (drop === "busy") return h("div", {}, zone, h("p", { class: "status busy" }, t.dropReading));
    if (!drop) return zone;
    const { files: list, plan } = drop;
    const confirm = () => {
      // Nothing was uploaded before this click. A slot filled meanwhile keeps its photo.
      for (const { slot, index } of plan.placed) if (!ctx.capture?.inputs[slot] && !state[slot].busy) picked(slot, list[index]!);
      drop = null;
      render();
    };
    return h("div", { class: "ask" },
      plan.placed.length ? h("ul", {}, ...plan.placed.map(({ slot, index }) => h("li", {}, t.dropPlace(slotText[slot].label, list[index]!.name))))
        : h("p", {}, t.dropNone),
      plan.unplaced.length ? h("ul", { class: "warnings" }, ...plan.unplaced.map(({ index, reason }) =>
        h("li", { class: "warning" }, t.dropSkipped(list[index]!.name, t.dropReason[reason])))) : null,
      plan.placed.length ? h("button", { onclick: confirm }, t.dropConfirm) : null,
      h("button", { class: "ghost", onclick: () => { drop = null; render(); } }, t.cancel));
  }

  async function takeFrame(slot: PhotoSlot, from: File) {
    state[slot] = { busy: t.frameSearching };
    render();
    try {
      const frames = await videoFrames(from, frameTimes((await videoSeconds(from)) ?? 0, 12));
      const measured: (Analysis | null)[] = [];
      for (const f of frames) measured.push(await analyze(f.image));
      const pick = nearestFrame(measured, slot);
      if (!screen?.isConnected) return;
      // The strip shows only frames whose angle can be read; the nearest to the target comes selected.
      const list = readableFrames(measured).map((i) => ({ url: URL.createObjectURL(frames[i]!.image),
        file: new File([frames[i]!.image], `${slot}-video.jpg`, { type: "image/jpeg" }),
        yaw: (measured[i] as { angles: { yaw: number } }).angles.yaw }));
      state[slot] = pick === null ? { error: t.frameNone } : { frames: { list, pick: readableFrames(measured).indexOf(pick) } };
    } catch {
      state[slot] = { error: t.frameNone };
    }
    render();
  }

  function frameBox(slot: PhotoSlot, st: SlotState) {
    const { list, pick } = st.frames!;
    const chosen = list[pick]!;
    const done = (use: boolean) => {
      list.forEach((f) => URL.revokeObjectURL(f.url));
      state[slot] = {};
      if (use) upload(slot, chosen.file); else render();
    };
    const select = (i: number) => { st.frames!.pick = Math.max(0, Math.min(list.length - 1, i)); render(); };
    const angle = frameAngle(chosen.yaw, slot);
    const box = h("div", { class: "ask frames", role: "dialog", tabindex: "-1", "aria-label": t.fromVideoTitle(slotText[slot].label),
      onkeydown: (e) => {
        const key = (e as KeyboardEvent).key;
        if (key === "ArrowLeft" || key === "ArrowRight") { e.preventDefault(); select(pick + (key === "ArrowLeft" ? -1 : 1)); }
        else if (key === "Enter") done(true);
        else if (key === "Escape") done(false);
      } },
      h("h3", {}, t.fromVideoTitle(slotText[slot].label)),
      h("p", {}, t.fromVideoLead(slotText[slot].label)),
      h("img", { src: chosen.url, alt: "" }),
      h("p", { class: "frame-angle" }, t.frameAngle(angle.deg, angle.target), angle.close ? " ✓" : ""),
      h("div", { class: "frame-strip" }, ...list.map((f, i) => h("button", { class: i === pick ? "frame selected" : "frame ghost",
        "aria-pressed": String(i === pick), onclick: () => select(i) }, h("img", { src: f.url, alt: "", width: "96" })))),
      h("p", { class: "hint" }, t.videoStays),
      h("button", { onclick: () => done(true) }, t.useFrame),
      h("button", { class: "ghost", onclick: () => done(false) }, t.cancel));
    queueMicrotask(() => { if (box.isConnected && !box.contains(document.activeElement)) box.focus(); });
    return box;
  }

  function openCamera(slot: PhotoSlot) {
    const done = () => { camera = null; render(); };
    camera = { slot, box: cameraBox(slot, slotText[slot].label, analyze, (file) => { camera = null; upload(slot, file); }, done,
      (file) => { camera = null; picked(slot, file); }) };
    render();
  }

  async function capture(): Promise<Capture> {
    if (!ctx.capture) ctx.setCapture(await api.createCapture());
    return ctx.capture!;
  }

  // Uploads run one after another, so each answer is the newest capture.
  function run(slot: Slot, busy: string, work: () => Promise<Capture | void>) {
    state[slot] = { busy };
    render();
    queue = queue.then(async () => {
      try {
        const c = await work();
        if (c) ctx.setCapture(c);
        state[slot] = {};
      } catch (e) {
        // A lost connection keeps the file: "Tekrar dene" uploads it again, and so does the connection coming back, once.
        state[slot] = retryable(e) ? { error: t.netLostText, lost: true, retry: () => run(slot, busy, work) }
          : { error: e instanceof ApiError ? e.message : t.unexpectedError };
      }
      render();
    });
  }

  const upload = (slot: Slot, file: File) =>
    run(slot, t.uploading, async () => {
      const c = await api.upload((await capture()).id, slot, file, file.name);
      remember(slot, file);
      return c;
    });

  async function picked(slot: Slot, file: File) {
    const { limits } = ctx;
    const seconds = slot === "video" ? await videoSeconds(file) : null;
    const check = checkFile(file, slot, limits, seconds);
    const types = (slot === "video" ? limits.video : limits.photo).types.map((x) => x.split("/")[1].toUpperCase());
    if (check.kind === "wrong_type") state[slot] = { error: t.wrongType(types.join(", ").replace("QUICKTIME", "MOV")) };
    else if (check.kind === "photo_too_big")
      state[slot] = { ask: { file, action: t.compress, busy: t.compressing, text: t.tooBigPhoto(+(file.size / MB).toFixed(1), limits.photo.max_bytes / MB),
        run: () => compressPhoto(file, limits.photo.max_bytes).catch(() => Promise.reject(new ApiError("compress", t.compressFailed))) } };
    else if (check.kind === "video_too_big") {
      const { max_seconds: maxSec, max_bytes: maxBytes } = limits.video;
      // Short enough but too big: compress and keep every second. Too long: only clipping helps (it also shrinks).
      const fix = videoFix(check.seconds, maxSec);
      const onlyBig = fix.mode === "compress";
      const sec = fix.seconds;
      const label = onlyBig ? t.compressingVideo : t.clippingVideo;
      const progress = (done: number) => {
        const text = t.working(label, Math.floor(done), Math.round(Math.min(sec, maxSec)));
        if (state[slot].busy && state[slot].busy !== text) { state[slot] = { busy: text }; render(); }
      };
      const mb = Math.round(file.size / MB);
      state[slot] = canClip()
        ? { ask: { file, busy: t.working(label, 0, Math.round(Math.min(sec, maxSec))),
            action: onlyBig ? t.compressVideo : t.clip,
            text: onlyBig ? t.bigVideo(mb, maxBytes / MB) : t.tooBigVideo(Math.round(check.seconds), mb, maxSec, maxBytes / MB),
            run: () => clipVideo(file, sec, maxBytes, progress).catch(() => Promise.reject(new ApiError("clip", t.clipFailed))) } }
        : { error: t.clipUnsupported };
    } else return upload(slot, new File([file], file.name, { type: fileType(file) }));
    render();
  }

  function accept(ask: NonNullable<SlotState["ask"]>, slot: Slot) {
    run(slot, ask.busy, async () => {
      const file = await ask.run();
      state[slot] = { busy: t.uploading };
      render();
      const c = await api.upload((await capture()).id, slot, file, file.name);
      remember(slot, file);
      return c;
    });
  }

  const warningList = (ws: QcWarning[]) =>
    ws.length ? h("ul", { class: "warnings" }, ...ws.map((w) => h("li", { class: w.severity }, w.message))) : null;

  function slotCard(slot: Slot) {
    const input = ctx.capture?.inputs[slot] ?? null;
    const st = state[slot];
    const filled = !!input && !st.busy;
    const isVideo = slot === "video";
    const types = (isVideo ? ctx.limits.video : ctx.limits.photo).types;
    const file = h("input", { type: "file", accept: [...types, ...(isVideo ? [] : [".heic", ".heif"])].join(","), hidden: true,
      onchange: (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) picked(slot, f); } }) as HTMLInputElement;
    const preview = previews.get(slot);
    const thumb = preview ? h("img", { src: preview, alt: "", onerror: (e) => (e.target as HTMLElement).replaceWith(poseIcon(YAW[slot])) }) : poseIcon(YAW[slot]);
    const status = st.busy ? h("p", { class: "status busy" }, st.busy)
      : filled && !hasError(ctx.capture!.qc, slot) ? h("p", { class: "status ok" }, `✓ ${t.ok}`) : null;
    return h("article", { class: `slot${filled ? " filled" : ""}${hasError(ctx.capture?.qc ?? null, slot) ? " bad" : ""}` },
      h("div", { class: "thumb" }, thumb),
      h("div", { class: "body" },
        h("h3", {}, slotText[slot].label),
        h("p", { class: "hint" }, slotText[slot].hint),
        status,
        st.error ? h("p", { class: "status error", role: "alert" }, st.lost ? h("strong", {}, `${t.netLost}. `) : null, st.error) : null,
        st.retry ? h("button", { onclick: st.retry }, t.tryAgain) : null,
        st.frames ? frameBox(slot as PhotoSlot, st) : null,
        camera?.slot === slot ? camera.box : null,
        !camera && slot !== "video" && !st.busy && !st.ask && cameraAvailable()
          ? h("button", { class: "ghost", onclick: () => openCamera(slot as PhotoSlot) }, t.fromCamera) : null,
        video && !st.busy && !st.ask && !st.frames && frameWanted(slot, filled, warningsFor(ctx.capture?.qc ?? null, slot).map((w) => w.code),
          filled && hasError(ctx.capture!.qc, slot))
          ? h("button", { class: "ghost", onclick: () => takeFrame(slot as PhotoSlot, video!) }, t.fromVideo) : null,
        filled ? warningList(warningsFor(ctx.capture!.qc, slot)) : null,
        st.ask ? h("div", { class: "ask" }, h("p", {}, st.ask.text),
          h("button", { onclick: () => accept(st.ask!, slot) }, st.ask.action),
          h("button", { class: "ghost", onclick: () => { state[slot] = {}; render(); } }, t.cancel)) : null,
        filled ? moveBox(slot) : null,
        h("div", { class: "actions" }, file,
          h("button", { class: filled ? "ghost" : "", disabled: !!st.busy || !!st.ask, onclick: () => file.click() },
            filled ? t.replace : isVideo ? t.pickVideo : t.pick),
          filled ? h("button", { class: "ghost", onclick: () => run(slot, t.checking, async () => {
            remember(slot, null);
            return api.removeInput(ctx.capture!.id, slot);
          }) }, t.remove) : null)));
  }

  async function start() {
    starting = true;
    topError = "";
    render();
    const result = await startOutcome(ctx.capture!.id, api);
    if (result.kind === "job") return ctx.startJob(result.job);
    topError = result.message; // the button works again: a failed start never leaves it locked
    starting = false;
    render();
  }

  function render() {
    const c = ctx.capture;
    const busy = SLOTS.some((s) => state[s].busy);
    root.replaceChildren(screen = h("div", { class: "screen" },
      h("header", {}, h("h1", {}, t.title), h("p", {}, t.tagline)),
      h("p", { class: "privacy" }, t.privacy),
      topError ? h("p", { class: "notice", role: "status" }, topError) : null,
      warningList(warningsFor(c?.qc ?? null, null)),
      dropBox(),
      h("h2", {}, t.required),
      h("section", { class: "slots" }, ...REQUIRED_SLOTS.map(slotCard)),
      h("h2", {}, t.optional),
      h("section", { class: "slots" }, ...SLOTS.filter((s) => !REQUIRED_SLOTS.includes(s)).map(slotCard)),
      h("footer", { class: "bar" },
        h("button", { class: "primary", disabled: !c?.ready || busy || starting || retryPending(SLOTS.map((s) => state[s])), onclick: start }, starting ? t.checking : t.start),
        !c?.ready ? h("p", { class: "hint" }, t.startHint) : null,
        c ? h("button", { class: "ghost danger", onclick: ctx.wipe }, t.deleteAll) : null),
    ));
  }

  // When the connection comes back, each slot that lost its upload tries once by itself.
  const online = () => {
    if (!screen?.isConnected) return window.removeEventListener("online", online);
    for (const slot of SLOTS) state[slot].retry?.();
  };
  window.addEventListener("online", online);
  render();
}
