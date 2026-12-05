// Upload screen (F1, F2): three required photo slots with pose drawings, optional profiles and video,
// QC warnings per slot, compress or clip before upload, start the job. docs/API.md 3.1 to 3.3.
import { api, ApiError } from "./api";
import { h, poseIcon } from "./dom";
import { canClip, checkFile, clipVideo, compressPhoto, fileType, videoSeconds } from "./media";
import { hasError, warningsFor } from "./qc";
import { slotText, t } from "./strings";
import type { Capture, Job, Limits, QcWarning, Slot } from "./types";
import { REQUIRED_SLOTS, SLOTS } from "./types";

const YAW: Record<Slot, number | null> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90, video: null };
const MB = 1024 * 1024;

interface SlotState { busy?: string; error?: string; ask?: { file: File; text: string; action: string; run: () => Promise<File> } }

export interface UploadCtx {
  limits: Limits;
  capture: Capture | null;
  setCapture(c: Capture | null): void;
  startJob(job: Job): void;
  notice?: string;
}

export function uploadScreen(root: HTMLElement, ctx: UploadCtx) {
  const state = Object.fromEntries(SLOTS.map((s) => [s, {}])) as Record<Slot, SlotState>;
  const previews = new Map<Slot, string>();
  let queue = Promise.resolve();
  let starting = false;
  let topError = ctx.notice ?? "";

  const setPreview = (slot: Slot, file: File | null) => {
    const old = previews.get(slot);
    if (old) URL.revokeObjectURL(old);
    if (file && slot !== "video") previews.set(slot, URL.createObjectURL(file));
    else previews.delete(slot);
  };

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
        state[slot] = { error: e instanceof ApiError ? e.message : t.unexpectedError };
      }
      render();
    });
  }

  const upload = (slot: Slot, file: File) =>
    run(slot, t.uploading, async () => {
      const c = await api.upload((await capture()).id, slot, file, file.name);
      setPreview(slot, file);
      return c;
    });

  async function picked(slot: Slot, file: File) {
    const { limits } = ctx;
    const seconds = slot === "video" ? await videoSeconds(file) : null;
    const check = checkFile(file, slot, limits, seconds);
    const types = (slot === "video" ? limits.video : limits.photo).types.map((x) => x.split("/")[1].toUpperCase());
    if (check.kind === "wrong_type") state[slot] = { error: t.wrongType(types.join(", ").replace("QUICKTIME", "MOV")) };
    else if (check.kind === "photo_too_big")
      state[slot] = { ask: { file, action: t.compress, text: t.tooBigPhoto(+(file.size / MB).toFixed(1), limits.photo.max_bytes / MB),
        run: () => compressPhoto(file, limits.photo.max_bytes).catch(() => Promise.reject(new ApiError("compress", t.compressFailed))) } };
    else if (check.kind === "video_too_big") {
      const sec = Math.min(limits.video.max_seconds, check.seconds || limits.video.max_seconds);
      state[slot] = canClip()
        ? { ask: { file, action: t.clip, text: t.tooBigVideo(Math.round(check.seconds), Math.round(file.size / MB), limits.video.max_seconds, limits.video.max_bytes / MB),
            run: () => clipVideo(file, sec, limits.video.max_bytes) } }
        : { error: t.clipUnsupported };
    } else return upload(slot, new File([file], file.name, { type: fileType(file) }));
    render();
  }

  function accept(ask: NonNullable<SlotState["ask"]>, slot: Slot) {
    const sec = ctx.limits.video.max_seconds;
    run(slot, slot === "video" ? t.clipping(sec) : t.compressing, async () => {
      const file = await ask.run();
      state[slot] = { busy: t.uploading };
      render();
      const c = await api.upload((await capture()).id, slot, file, file.name);
      setPreview(slot, file);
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
        st.error ? h("p", { class: "status error", role: "alert" }, st.error) : null,
        filled ? warningList(warningsFor(ctx.capture!.qc, slot)) : null,
        st.ask ? h("div", { class: "ask" }, h("p", {}, st.ask.text),
          h("button", { onclick: () => accept(st.ask!, slot) }, st.ask.action),
          h("button", { class: "ghost", onclick: () => { state[slot] = {}; render(); } }, t.cancel)) : null,
        h("div", { class: "actions" }, file,
          h("button", { class: filled ? "ghost" : "", disabled: !!st.busy || !!st.ask, onclick: () => file.click() },
            filled ? t.replace : isVideo ? t.pickVideo : t.pick),
          filled ? h("button", { class: "ghost", onclick: () => run(slot, t.checking, async () => {
            setPreview(slot, null);
            return api.removeInput(ctx.capture!.id, slot);
          }) }, t.remove) : null)));
  }

  async function start() {
    starting = true;
    topError = "";
    render();
    try {
      ctx.startJob(await api.startJob(ctx.capture!.id));
      return;
    } catch (e) {
      const err = e as ApiError;
      if (err.code === "job_active" && typeof err.params.job_id === "string") return ctx.startJob(await api.getJob(err.params.job_id));
      topError = err.message ?? t.unexpectedError;
    }
    starting = false;
    render();
  }

  async function wipe() {
    if (!ctx.capture || !confirm(t.deleteConfirm)) return;
    await api.deleteCapture(ctx.capture.id).catch(() => undefined);
    for (const s of SLOTS) setPreview(s, null);
    ctx.setCapture(null);
    topError = t.deleted;
    render();
  }

  function render() {
    const c = ctx.capture;
    const busy = SLOTS.some((s) => state[s].busy);
    root.replaceChildren(h("div", { class: "screen" },
      h("header", {}, h("h1", {}, t.title), h("p", {}, t.tagline)),
      h("p", { class: "privacy" }, t.privacy),
      topError ? h("p", { class: "notice", role: "status" }, topError) : null,
      warningList(warningsFor(c?.qc ?? null, null)),
      h("h2", {}, t.required),
      h("section", { class: "slots" }, ...REQUIRED_SLOTS.map(slotCard)),
      h("h2", {}, t.optional),
      h("section", { class: "slots" }, ...SLOTS.filter((s) => !REQUIRED_SLOTS.includes(s)).map(slotCard)),
      h("footer", { class: "bar" },
        h("button", { class: "primary", disabled: !c?.ready || busy || starting, onclick: start }, starting ? t.checking : t.start),
        !c?.ready ? h("p", { class: "hint" }, t.startHint) : null,
        c ? h("button", { class: "ghost danger", onclick: wipe }, t.deleteAll) : null),
    ));
  }

  render();
}
