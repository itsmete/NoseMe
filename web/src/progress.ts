// Progress screen (F18): polls GET /api/v1/jobs/{id} every poll_ms. docs/API.md 3.3. Look: MC's processing draft
// in #184: the forming head is the screen, then the title, one line and a thin bar; no clock, no stage list.
import { api } from "./api";
import { h } from "./dom";
import type { Forming } from "./forming";
import { pollJob } from "./poll";
import { clockStart } from "./prefetch";
import { startOutcome } from "./start";
import { t } from "./strings";
import { topbar } from "./topbar";
import type { Capture, Job } from "./types";

export interface ProgressCtx {
  pollMs: number;
  job: Job;
  /** The capture, for the big clock from its first upload; null if unknown. */
  capture: Capture | null;
  /** `shownMs`: the big clock's value when done was seen, so the editor's clock goes on from there. */
  done(job: Job, shownMs: number): void;
  back(message: string): void;
  /** "Tekrar dene" started a new job for the same photos: follow it. */
  restart(job: Job): void;
  wipe(): void;
}

/**
 * Title ("Model hazırlanamadı" when failed), the one line under it and whether the bar shows. The line is a network problem first, then the queue
 * position while queued, "Bu sayfayı kapatmayın…" while working, and nothing once done or failed (the error sits
 * below). The API's stage message is not shown (MC: no second by second account).
 */
export function screenState(job: Job, netError: string): { title: string; line: string; bar: boolean } {
  const live = job.status === "queued" || job.status === "running";
  const line = netError ? netError
    : job.status === "queued" && job.queue_position > 0 ? t.queuedLine(job.queue_position)
    : live ? t.keepOpen : "";
  const title = job.status === "done" ? t.modelReady : job.status === "failed" ? t.failedTitle : t.progressTitle;
  return { title, line, bar: live };
}

export interface RetryDeps {
  start(): Promise<{ kind: "job"; job: Job } | { kind: "error"; message: string }>;
  /** True once the screen is gone (Fotoğraflara dön, Verilerimi sil, a reload): then nothing may follow. */
  closed(): boolean;
  restart(job: Job): void;
  showError(message: string): void;
}

/** "Tekrar dene": start a new job for the same photos and follow it, unless the person left meanwhile. */
export async function retryJob(d: RetryDeps): Promise<void> {
  const r = await d.start();
  if (d.closed()) return;
  if (r.kind === "job") d.restart(r.job);
  else d.showError(r.message);
}

export function progressScreen(root: HTMLElement, ctx: ProgressCtx): () => void {
  let job = ctx.job;
  let seenAt = performance.now();
  let netError = "";
  let shownMs = 0;
  let closed = false;
  let forming: Forming | null = null;

  const fill = h("i", {});
  const bar = h("div", { class: "meter", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-label": t.progressTitle }, fill);
  const title = h("h1", { class: "h1" });
  const line = h("p", { class: "lead", "aria-live": "polite" });
  const stage = h("figure", { class: "stage", "aria-hidden": "true" });
  const result = h("section", { class: "result failed", hidden: true, role: "alert" });
  const page = h("div", { class: "processing" },
    stage, h("section", { class: "info" }, title, line, bar, result));
  root.replaceChildren(topbar("model", ctx.wipe), page);
  // The demo head, never the person's (decision 20). Without it (404, no WebGL) only the title and the bar stay.
  void import("./forming").then((m) => m.formingHead(stage)).then((f) => {
    if (closed) return f?.stop();
    if (!f) return stage.remove();
    forming = f; f.setJob(job);
  }, () => stage.remove());

  function draw() {
    const p = Math.round(job.progress * 100);
    const s = screenState(job, netError);
    fill.style.width = `${p}%`;
    bar.setAttribute("aria-valuenow", String(p));
    bar.hidden = !s.bar;
    title.textContent = s.title;
    line.textContent = s.line;
    forming?.setJob(job);
  }

  // The job's time runs between polls: the last elapsed_ms plus the local time since it came, never back. Not on
  // screen any more (#184); at done the editor's clock chip goes on from the time since the first upload (row 18).
  const shownBig = () => {
    const live = job.status === "queued" || job.status === "running";
    shownMs = Math.max(shownMs, job.elapsed_ms + (live ? performance.now() - seenAt : 0));
    return clockStart(ctx.capture, { created_at: job.created_at, elapsed_ms: shownMs });
  };

  draw();
  const stopPolling = pollJob({
    job, pollMs: ctx.pollMs, getJob: api.getJob, done: (j) => ctx.done(j, shownBig()), back: ctx.back,
    failed: (j) => { job = j; draw(); showFailed(j); },
    update(next, error) { shownBig(); job = next; netError = error; seenAt = performance.now(); draw(); },
  });
  // Failed in place: the error with a diamond, "Fotoğraflara dön" and "Tekrar dene".
  function showFailed(j: Job) {
    const msg = h("p", { class: "msg" }, failedIcon(), h("span", {}, j.error?.message ?? t.unexpectedError));
    const retry = h("button", { type: "button", class: "primary", onclick: () => {
      retry.setAttribute("disabled", "");
      return retryJob({
        start: () => startOutcome(j.capture_id, api), closed: () => closed, restart: ctx.restart,
        showError: (m) => { msg.lastChild!.textContent = m; retry.removeAttribute("disabled"); },
      });
    } }, t.tryAgain) as HTMLButtonElement;
    result.replaceChildren(msg, h("div", { class: "acts" },
      h("button", { type: "button", onclick: () => ctx.back("") }, t.retry), retry));
    result.hidden = false;
    page.classList.add("failed"); // the head gets smaller so the actions fit above the fold
    retry.focus({ preventScroll: true }); // keyboard users land on the actions
    result.scrollIntoView({ block: "nearest" });
  }

  return () => { closed = true; stopPolling(); forming?.stop(); };
}

// The diamond of a failed state (README: status is a shape, the word sits next to it).
function failedIcon(): SVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = '<path d="M8 1.8l6.2 6.2L8 14.2 1.8 8z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>'; // fixed markup
  return svg;
}
