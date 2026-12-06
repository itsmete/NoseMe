// Progress screen (F18): polls GET /api/v1/jobs/{id} every poll_ms. docs/API.md 3.3. Look: MC's processing draft
// in #184: the forming head is the screen, then the title, one line and a thin bar; no clock, no stage list.
import { api } from "./api";
import { h } from "./dom";
import type { Forming } from "./forming";
import { pollJob } from "./poll";
import { startOutcome, type StartResult } from "./start";
import { t } from "./strings";
import { topbar } from "./topbar";
import type { Job } from "./types";

export interface ProgressCtx {
  pollMs: number;
  job: Job;
  done(job: Job): void;
  back(message: string): void;
  /** "Tekrar dene" started a new job for the same photos: follow it. */
  restart(job: Job): void;
  wipe(): void;
}

/**
 * Title ("Model hazırlanamadı" when failed), the one line under it and whether the bar shows. The line is a network problem first, then the queue
 * position while queued, "Bu sayfayı kapatmayın…" while working, "Model açılıyor" once done (#245) and nothing when failed
 * (the error sits below). The API's stage message is not shown (MC: no second by second account).
 */
export function screenState(job: Job, netError: string): { title: string; line: string; bar: boolean } {
  const live = job.status === "queued" || job.status === "running";
  const line = netError ? netError
    : job.status === "queued" && job.queue_position > 0 ? t.queuedLine(job.queue_position)
    : live ? t.keepOpen
    : job.status === "done" ? t.opening : "";
  const title = job.status === "done" ? t.modelReady : job.status === "failed" ? t.failedTitle : t.progressTitle;
  return { title, line, bar: live };
}

/** How long the done screen stays before the editor opens by itself: the head settles first (MC's #245, no button). */
export const HANDOFF_MS = 1400;

/** Opens the editor after `ms`. Returns the function that cancels it, for when the person leaves before then. */
export function handOff(job: Job, ms: number, open: (job: Job) => void): () => void {
  const id = setTimeout(() => open(job), ms);
  return () => clearTimeout(id);
}

export interface OpenDeps<M> {
  /** Stops the screen before. */
  prev(): void;
  /** True when that screen is the processing screen: it stays (title, "Model açılıyor", the head) while the editor loads. */
  keep: boolean;
  /** Otherwise (a reload on a done job, Tekrar dene after no connection) this shows "Model açılıyor" meanwhile. */
  notice(): void;
  load(): Promise<M>;
  /** Draws the editor; returns its stop. It calls `release` once it shows, which stops the screen before then, so the
   *  processing head stays until the editor can draw (no blink). */
  open(mod: M, release: () => void): () => void;
  /** The editor module did not load and nobody left meanwhile. */
  failed(): void;
}

/**
 * The hand-off (README Processing row, draft: processing goes straight into the editor): until the editor can draw,
 * the processing screen stays on as it is, never a bare notice. Returns the stop for whatever is on screen.
 */
export function openEditor<M>(d: OpenDeps<M>): () => void {
  let closed = false;
  let current = d.prev;
  if (!d.keep) { d.prev(); d.notice(); current = () => {}; }
  d.load().then((mod) => {
    if (closed) return;
    let released = false;
    const prev = current, release = () => { if (!released) { released = true; prev(); } };
    const stopEditor = d.open(mod, release);
    current = () => { release(); stopEditor(); };
  }, () => { if (!closed) d.failed(); });
  return () => { closed = true; current(); };
}

export interface RetryDeps {
  start(): Promise<StartResult>;
  /** The capture is gone (404): the screen forgets it (DK code check E). */
  gone(): void;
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
  else if (r.kind === "gone") d.gone();
  else d.showError(r.message);
}

export function progressScreen(root: HTMLElement, ctx: ProgressCtx): () => void {
  let job = ctx.job;
  let netError = "";
  let closed = false;
  let forming: Forming | null = null;
  let cancelHandOff = () => {};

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

  draw();
  const stopPolling = pollJob({
    job, pollMs: ctx.pollMs, getJob: api.getJob, back: ctx.back,
    done: (j) => { job = j; draw(); cancelHandOff = handOff(j, HANDOFF_MS, ctx.done); },
    failed: (j) => { job = j; draw(); showFailed(j); },
    update(next, error) { job = next; netError = error; draw(); },
  });
  // Failed in place: the error with a diamond, "Fotoğraflara dön" and "Tekrar dene".
  function showFailed(j: Job) {
    const msg = h("p", { class: "msg" }, failedIcon(), h("span", {}, j.error?.message ?? t.unexpectedError));
    const retry = h("button", { type: "button", class: "btn btn-primary", onclick: () => {
      retry.setAttribute("disabled", "");
      return retryJob({
        start: () => startOutcome(j.capture_id, api), closed: () => closed, restart: ctx.restart, gone: () => ctx.back(t.states.notFound.title),
        showError: (m) => { msg.lastChild!.textContent = m; retry.removeAttribute("disabled"); },
      });
    } }, t.tryAgain) as HTMLButtonElement;
    result.replaceChildren(msg, h("div", { class: "acts" },
      h("button", { type: "button", class: "btn", onclick: () => ctx.back("") }, t.retry), retry));
    result.hidden = false;
    page.classList.add("failed"); // the head gets smaller so the actions fit above the fold
    retry.focus({ preventScroll: true }); // keyboard users land on the actions
    result.scrollIntoView({ block: "nearest" });
  }

  return () => { closed = true; stopPolling(); cancelHandOff(); forming?.stop(); };
}

// The diamond of a failed state (README: status is a shape, the word sits next to it).
function failedIcon(): SVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = '<path d="M8 1.8l6.2 6.2L8 14.2 1.8 8z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>'; // fixed markup
  return svg;
}
