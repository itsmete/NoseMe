// Start: read the limits once, resume a capture from this tab's session, then show the right screen.
import { api, ApiError } from "./api";
import { clock, h } from "./dom";
import { progressScreen } from "./progress";
import { resumeTarget } from "./resume";
import { t } from "./strings";
import { wipeOutcome } from "./wipe";
import type { Capture, Job, Limits } from "./types";
import { uploadScreen } from "./upload";

const root = document.getElementById("app")!;
const KEY = "noseme.capture"; // sessionStorage: gone when the tab closes, so a shared device keeps nothing
let limits: Limits;
let capture: Capture | null = null;
let stop = () => {};

function setCapture(c: Capture | null) {
  capture = c;
  if (c) sessionStorage.setItem(KEY, c.id);
  else sessionStorage.removeItem(KEY);
}

async function wipe() {
  if (capture) {
    if (!confirm(t.deleteConfirm)) return;
    const result = await wipeOutcome(capture.id, api);
    if (result.kind === "error") return showWipeError(result.message); // keep the id: the photos may still be there
  }
  setCapture(null);
  showUpload(t.deleted);
}

/** Shown above the current screen; the next screen replaces it. The button can be pressed again. */
function showWipeError(message: string) {
  root.querySelector(".wipe-error")?.remove();
  root.prepend(h("p", { class: "status error wipe-error", role: "alert" }, message));
  scrollTo({ top: 0 });
}

function showUpload(notice?: string) {
  stop();
  uploadScreen(root, { limits, setCapture, startJob: showProgress, wipe, notice, get capture() { return capture; } });
}

function showProgress(job: Job) {
  stop();
  stop = progressScreen(root, { pollMs: limits.poll_ms, job, done: showDone, back: showUpload, wipe });
}

// The model is ready: the time it took (F18), then the editor on request.
function showDone(job: Job) {
  stop();
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.doneTitle)),
    h("p", { class: "elapsed" }, t.elapsed(clock(job.elapsed_ms))),
    h("footer", { class: "bar" },
      h("button", { class: "primary", onclick: () => showEditor(job) }, t.openEditor),
      h("button", { class: "ghost danger", onclick: wipe }, t.deleteAll)),
  );
}

// three.js comes with the editor module, only when it is opened.
async function showEditor(job: Job) {
  stop();
  let cancelled = false;
  stop = () => { cancelled = true; };
  root.replaceChildren(h("p", { class: "notice", role: "status" }, t.loadingModel));
  let mod: typeof import("./editor-screen");
  try {
    mod = await import("./editor-screen");
  } catch {
    if (cancelled) return;
    root.replaceChildren(h("p", { class: "status error", role: "alert" }, t.networkError),
      h("button", { onclick: () => showEditor(job) }, t.tryAgain));
    return;
  }
  if (!cancelled) stop = mod.editorScreen(root, { job, wipe });
}

async function boot() {
  root.replaceChildren(h("p", { class: "notice" }, t.connecting));
  try {
    limits = await api.limits();
  } catch (e) {
    root.replaceChildren(h("p", { class: "status error", role: "alert" }, (e as ApiError).message),
      h("button", { onclick: boot }, t.tryAgain));
    return;
  }
  const r = await resumeTarget(sessionStorage.getItem(KEY), api);
  if (r.screen === "retry") {
    root.replaceChildren(h("p", { class: "status error", role: "alert" }, r.message), h("button", { onclick: boot }, t.tryAgain));
    return;
  }
  if (r.screen === "upload") {
    if (r.forget) setCapture(null);
    else if (r.capture) setCapture(r.capture);
    return showUpload(r.notice);
  }
  setCapture(r.capture);
  if (r.screen === "progress") showProgress(r.job);
  else showDone(r.job);
}

boot();
