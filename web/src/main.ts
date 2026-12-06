// Start: read the limits once, resume a capture from this tab's session, then show the right screen.
import { api, ApiError } from "./api";
import { captureScreen, type Shots } from "./capture";
import { confirmRestart } from "./confirm";
import { h } from "./dom";
import { homePage } from "./draft/home";
import { processingPage } from "./draft/processing";
import { statePage } from "./draft/states";
import { uploadPage } from "./draft/upload";
import { leaveDraft } from "./draft/page";
import { loadEditorModule } from "./prefetch";
import { openEditor } from "./progress";
import { landing, resumeTarget, startScreen } from "./resume";
import { mark, pageOf, type Page } from "./router";
import { retryQuietly } from "./state-screen";
import { t } from "./strings";
import { applySavedTheme } from "./theme";
import { setRestart } from "./topbar";
import { wipeOutcome } from "./wipe";
import type { Capture, Job, Limits } from "./types";
import { cameraAvailable } from "./webcam";

const root = document.getElementById("app")!;
applySavedTheme(); // the sun / moon choice kept in this browser (design #399)
const KEY = "noseme.capture"; // sessionStorage: gone when the tab closes, so a shared device keeps nothing
let limits: Limits;
let capture: Capture | null = null;
let stop = () => {};
let lastJob: Job | null = null; // the job the progress or editor screen shows, for the back button
let starting = true; // the first screen replaces the address the page opened with; later moves add entries

/** Every screen says where it is in the address bar (router.ts). */
function at(page: Page) {
  mark(page, starting);
  starting = false;
}

function setCapture(c: Capture | null) {
  capture = c;
  if (c) sessionStorage.setItem(KEY, c.id);
  else sessionStorage.removeItem(KEY);
}

/** Every job's saved edits (DK U, editor.ts) live in this tab's sessionStorage too; Verilerimi sil clears them all. */
function clearEdits() {
  for (let i = sessionStorage.length - 1; i >= 0; i--) {
    const k = sessionStorage.key(i);
    if (k?.startsWith("noseme.edits.")) sessionStorage.removeItem(k);
  }
}

/** "Verilerimi sil" once asked (the drafted screens ask in their own sheet, draft/chrome.ts openDelete). Resolves to
 * the server's message when the delete failed: the sheet then stays open and says it (sheets.js). */
async function wipeNow(): Promise<string | null> {
  if (capture) {
    const result = await wipeOutcome(capture.id, api);
    if (result.kind === "error") return result.message; // keep the id: the photos may still be there
  }
  setCapture(null);
  lastJob = null;
  clearEdits();
  showHome(true); // home, never straight to upload (#731 c), with the draft's toast from below (MC, 6 Dec)
  scrollTo({ top: 0 });
  return null;
}

/** "Baştan başla" (MC, 6 Dec): new photos from the start. The old capture is deleted on the server as "Verilerimi sil"
 * does (hub on #472: once this tab forgets its id, nothing could reach it), then the upload screen opens empty. */
setRestart(async () => {
  if (!(await confirmRestart())) return;
  await restartNow();
});

/** "Baştan başla" once asked (the drafted screens ask in their own sheet, draft/chrome.ts openRestart). */
async function restartNow(): Promise<string | null> {
  if (capture) {
    const result = await wipeOutcome(capture.id, api);
    if (result.kind === "error") return result.message; // keep the id: the photos may still be there
  }
  setCapture(null);
  lastJob = null;
  clearEdits();
  showUpload();
  scrollTo({ top: 0 });
  return null;
}

/**
 * The landing page (decision 20): only when there is nothing to resume. "Başla" opens the capture guide where the
 * browser gives a camera, otherwise the upload screen.
 */
function showHome(deleted = false) {
  at("home");
  stop();
  stop = homePage(begin, { deleted }); // MC's approved draft as it is (src/draft/home.ts)
}

/** A screen not drafted yet: the app's own look comes back (src/draft/page.ts). */
function legacy() {
  leaveDraft();
}

/** "Başla": the capture guide on a phone with a camera; a laptop, the demo machine too, goes to upload (design README). */
function begin() {
  if (location.hash) history.replaceState(null, "", location.pathname + location.search); // "#how" belongs to home
  if (startScreen(matchMedia("(pointer: coarse)").matches, cameraAvailable()) === "capture") showCapture(); else showUpload();
  scrollTo({ top: 0 }); // Başla sits at the bottom of home; the next screen starts at its top
}

/**
 * No connection (states.html "offline"): the triangle, "Bağlantı bekleniyor" with a pulse, and Tekrar dene. The app
 * also checks quietly every few seconds and when the browser is back online, then carries on where it was. Another
 * error from the server keeps the same screen with the server's own words.
 */
function showOffline(again: () => void, e?: unknown) {
  stop();
  // No answer at all, or a 5xx with no API body (a proxy in front of a stopped server): both are "no connection".
  const network = !(e instanceof ApiError) || e.code === "network" || (e.status >= 500 && e.message === t.unexpectedError);
  const page = statePage("offline", { text: network ? undefined : (e as ApiError).message, onDelete: capture ? () => wipeNow() : undefined,
    actions: [{ label: t.states.offline.action, run: () => again(), primary: true }] }); // MC's approved draft (src/draft/states.ts)
  const quiet = network ? retryQuietly(() => api.limits(), again) : () => {};
  stop = () => { quiet(); page(); };
}

/**
 * The queue is full (states.html "queueFull", 429 `queue_full`): the half circle, "Yer bekleniyor", Şimdi dene. The
 * app tries again quietly every 30 s (the server's Retry-After) and carries on by itself once there is room.
 */
function showQueueFull(probe: () => Promise<unknown>, go: () => void) {
  stop();
  const now = () => probe().then(go, (e) => (e instanceof ApiError && e.code === "queue_full" ? undefined : showOffline(() => showQueueFull(probe, go), e)));
  const page = statePage("queueFull", { onDelete: capture ? () => wipeNow() : undefined,
    actions: [{ label: t.states.queueFull.action, run: now, primary: true }] }); // MC's approved draft (src/draft/states.ts)
  const quiet = retryQuietly(probe, go, 30000);
  stop = () => { quiet(); page(); };
}

/** The capture went away while a screen used it (deleted or expired): forget its id, then the notFound state. */
function gone() {
  setCapture(null);
  showNotFound();
}

/** The kept capture is gone (deleted or expired, states.html "notFound"): say so, then start again. */
function showNotFound() {
  stop();
  stop = statePage("notFound", { actions: [{ label: t.states.notFound.action, run: begin, primary: true }] }); // the draft (src/draft/states.ts)
}

function showCapture() {
  at("capture");
  stop();
  legacy();
  stop = captureScreen(root, (shots, notice) => showUpload(notice, shots));
}

function showUpload(notice?: string, shots?: Shots) {
  at("upload");
  stop();
  // MC's approved draft as it is (src/draft/upload.ts); its own sheets ask before deleting or starting over.
  // No connection or a full queue while a photo went up, or a full queue at Modeli oluştur: the approved states, the
  // app's quiet retry behind them (hub, 6 Dec); the page then opens again and sends the photos that waited.
  const again = (pending?: Shots) => () => showUpload(undefined, pending);
  const paused = (kind: "offline" | "queueFull", pending: Shots) =>
    kind === "offline" ? showOffline(again(pending)) : showQueueFull(() => api.limits(), again(pending));
  const queueFull = () => {
    let job: Job | null = null;
    showQueueFull(async () => { if (capture) job = await api.startJob(capture.id); }, () => (job ? showProgress(job) : showUpload()));
  };
  stop = uploadPage({ limits, setCapture, startJob: showProgress, notice, shots, gone, paused, queueFull, get capture() { return capture; },
    wipe: () => wipeNow(), restartAll: () => restartNow(), go: (href) => { history.pushState(null, "", href); dispatchEvent(new PopStateEvent("popstate")); } });
}

function showProgress(job: Job) {
  at("progress");
  lastJob = job;
  stop();
  loadEditorModule().catch(() => {}); // #115: three.js loads while the job runs; a failure is retried on open
  // back(message) comes only from a 404 on the job: its capture is gone, so forget it (DK code check E); "" is the button.
  // MC's approved draft as it is (src/draft/processing.ts).
  stop = processingPage({ pollMs: limits.poll_ms, job, done: showEditor, back: (m) => (m ? gone() : showUpload()), restart: showProgress,
    wipe: () => wipeNow(), restartAll: () => restartNow(), go: (href) => { history.pushState(null, "", href); dispatchEvent(new PopStateEvent("popstate")); } });
}

// The model is ready: the editor opens by itself (#115). three.js comes with the editor module. Until it can draw,
// the processing screen stays as it is (title, "Model açılıyor", the head); with no such screen, "Model açılıyor".
function showEditor(job: Job) {
  at("editor");
  lastJob = job;
  const keep = !!document.querySelector("body > #page"); // the drafted model screen is still up (src/draft/processing.ts)
  stop = openEditor({
    prev: stop, keep, load: loadEditorModule,
    notice: () => { legacy(); root.replaceChildren(h("p", { class: "notice", role: "status" }, t.opening)); },
    // MC's approved drafts as they are (src/draft/editor.ts); the drafts' sheets ask before deleting or starting over.
    open: (mod, release) => mod.editorPage({ job, keep, release, wipe: () => wipeNow(), restartAll: () => restartNow(),
      go: (href) => { history.pushState(null, "", href); dispatchEvent(new PopStateEvent("popstate")); } }), // no blink after the hand-off
    failed: () => showOffline(() => showEditor(job)),
  });
}

async function boot() {
  root.replaceChildren(h("p", { class: "notice" }, t.connecting));
  try {
    limits = await api.limits();
  } catch (e) {
    return showOffline(boot, e);
  }
  const r = await resumeTarget(sessionStorage.getItem(KEY), api);
  // A network failure says t.networkError; anything else keeps the server's words on the same screen.
  if (r.screen === "retry") return showOffline(boot, r.message === t.networkError ? undefined : new ApiError("server", r.message));
  if (r.screen === "upload") {
    if (r.forget) { setCapture(null); return showNotFound(); }
    else if (r.capture) setCapture(r.capture);
    const want = pageOf(location.pathname); // an address typed or kept: its screen, where nothing says otherwise
    if (want === "capture") return showCapture();
    return landing(r) === "upload" || want === "upload" ? showUpload(r.notice) : showHome();
  }
  setCapture(r.capture);
  if (r.screen === "progress") showProgress(r.job);
  else showEditor(r.job);
}

// Back and forward: the screen of that address. The model and the editor follow the job as it is now (a finished job
// opens the editor, so the back button cannot reopen a forming head that is already done).
addEventListener("popstate", () => {
  const p = pageOf(location.pathname);
  starting = true; // the address is already there; a redirect from here must not add another entry
  if (p === "home") showHome();
  else if (p === "capture") showCapture();
  else if (p === "upload" && !(lastJob && capture)) showUpload();
  else if (p && lastJob && capture) {
    // Back to the photos while the model forms: nothing there can start a second one (the server answers 409), so
    // the forming head stays, at its own address (hub on #468).
    void api.getJob(lastJob.id).then((j) => {
      if (j.status === "failed") showUpload(j.error?.message);
      else if (j.status !== "done") showProgress(j);
      else if (p === "upload") showUpload();
      else showEditor(j);
    }, () => boot());
  } else void boot();
});

boot();
