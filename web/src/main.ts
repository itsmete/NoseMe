// Start: read the limits once, resume a capture from this tab's session, then show the right screen.
import { api, ApiError } from "./api";
import { clock, h } from "./dom";
import { progressScreen } from "./progress";
import { t } from "./strings";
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
  if (capture && !confirm(t.deleteConfirm)) return;
  if (capture) await api.deleteCapture(capture.id).catch(() => undefined);
  setCapture(null);
  showUpload(t.deleted);
}

function showUpload(notice?: string) {
  stop();
  uploadScreen(root, { limits, setCapture, startJob: showProgress, notice, get capture() { return capture; } });
}

function showProgress(job: Job) {
  stop();
  stop = progressScreen(root, { pollMs: limits.poll_ms, job, done: showDone, back: showUpload, wipe });
}

// Placeholder until the editor (#18) takes over from here.
function showDone(job: Job) {
  stop();
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.doneTitle)),
    h("p", { class: "elapsed" }, t.elapsed(clock(job.elapsed_ms))),
    h("footer", { class: "bar" },
      h("button", { class: "primary", disabled: true }, t.openEditor),
      h("button", { class: "ghost danger", onclick: wipe }, t.deleteAll)),
  );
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
  const id = sessionStorage.getItem(KEY);
  if (id) {
    try {
      setCapture(await api.getCapture(id));
      if (capture!.job_id) {
        const job = await api.getJob(capture!.job_id);
        if (job.status !== "failed") return job.status === "done" ? showDone(job) : showProgress(job);
      }
    } catch {
      setCapture(null); // deleted or expired: start fresh
    }
  }
  showUpload();
}

boot();
