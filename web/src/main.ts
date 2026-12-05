// Start: read the limits once, resume a capture from this tab's session, then show the right screen.
import { api, ApiError } from "./api";
import { captureScreen, type Shots } from "./capture";
import { h } from "./dom";
import { homeScreen } from "./home";
import { editorClock, loadEditorModule } from "./prefetch";
import { progressScreen } from "./progress";
import { landing, resumeTarget, startScreen } from "./resume";
import { t } from "./strings";
import { wipeOutcome } from "./wipe";
import type { Capture, Job, Limits } from "./types";
import { uploadScreen } from "./upload";
import { cameraAvailable } from "./webcam";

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

/**
 * The landing page (decision 20): only when there is nothing to resume. "Başla" opens the capture guide where the
 * browser gives a camera, otherwise the upload screen.
 */
function showHome() {
  stop();
  // Phones only (design README): a laptop, the demo machine too, goes to upload ("Kamerayla çek" per slot).
  const coarse = matchMedia("(pointer: coarse)").matches;
  stop = homeScreen(root, () => (startScreen(coarse, cameraAvailable()) === "capture" ? showCapture() : showUpload()));
}

function showCapture() {
  stop();
  stop = captureScreen(root, (shots, notice) => showUpload(notice, shots));
}

function showUpload(notice?: string, shots?: Shots) {
  stop();
  stop = uploadScreen(root, { limits, setCapture, startJob: showProgress, wipe, notice, shots, get capture() { return capture; } });
}

function showProgress(job: Job) {
  stop();
  loadEditorModule().catch(() => {}); // #115: three.js loads while the job runs; a failure is retried on open
  stop = progressScreen(root, { pollMs: limits.poll_ms, job, capture, done: (j, shown) => showEditor(j, true, editorClock(j, true, capture, () => performance.now(), shown)), back: (m) => showUpload(m || undefined), restart: showProgress, wipe });
}

// The model is ready: the editor opens by itself (#115). Straight from the progress screen (`live`) the clock
// runs until the first frame (F18); it starts here, before the module wait. three.js comes with the editor module.
async function showEditor(job: Job, live = false, clock = editorClock(job, live, capture, () => performance.now())) {
  stop();
  let cancelled = false;
  stop = () => { cancelled = true; };
  root.replaceChildren(h("p", { class: "notice", role: "status" }, t.loadingModel));
  let mod: typeof import("./editor-screen");
  try {
    mod = await loadEditorModule();
  } catch {
    if (cancelled) return;
    root.replaceChildren(h("p", { class: "status error", role: "alert" }, t.networkError),
      h("button", { onclick: () => showEditor(job, live, clock) }, t.tryAgain));
    return;
  }
  if (!cancelled) stop = mod.editorScreen(root, { job, wipe, clock });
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
    return landing(r) === "upload" ? showUpload(r.notice) : showHome();
  }
  setCapture(r.capture);
  if (r.screen === "progress") showProgress(r.job);
  else showEditor(r.job);
}

boot();
