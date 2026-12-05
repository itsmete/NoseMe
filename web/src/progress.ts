// Progress screen (F18): polls GET /api/v1/jobs/{id} every poll_ms, counts the seconds between polls,
// shows the stage list and the API's Turkish message. docs/API.md 3.3. Look: web/design/drafts/processing.html.
import { api } from "./api";
import { clock, h, narrowSeps } from "./dom";
import { pollJob } from "./poll";
import { clockStart } from "./prefetch";
import { startOutcome } from "./start";
import { stageText, t } from "./strings";
import { topbar } from "./topbar";
import type { Capture, Job } from "./types";
import { STAGES } from "./types";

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

/** The lead line: the queue position while queued, nothing while failed (the error sits below), else the API's line. */
export function leadLine(job: Job, netError: string): string {
  if (netError) return netError;
  if (job.status === "failed") return "";
  if (job.status === "queued" && job.queue_position > 0) return t.queuedLine(job.queue_position);
  return job.message;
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

export type StageState = "done" | "running" | "waiting" | "failed";

/** The state of each stage: before the current one done, the current one running (or failed), the rest waiting. */
export function stageStates(job: Job): StageState[] {
  const here = STAGES.indexOf(job.stage!);
  return STAGES.map((_, i) => {
    if (job.status === "done" || (here >= 0 && i < here)) return "done";
    if (i === here) return job.status === "failed" ? "failed" : "running";
    return "waiting";
  });
}

export function progressScreen(root: HTMLElement, ctx: ProgressCtx): () => void {
  let job = ctx.job;
  let seenAt = performance.now();
  let netError = "";
  let shownMs = 0;
  let shownBig = 0;
  let closed = false;

  const fill = h("i", {});
  const bar = h("div", { class: "meter", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100" }, fill);
  const pct = h("span", {});
  const big = h("span", { class: "time" });
  const model = h("span", { class: "part" });
  const message = h("p", { class: "lead", "aria-live": "polite" });
  const stages = h("ol", { class: "stages" });
  const result = h("section", { class: "result failed", hidden: true, role: "alert" });
  root.replaceChildren(topbar("model", ctx.wipe), h("div", { class: "processing" },
    h("section", { class: "head" }, h("h1", { class: "h1" }, t.progressTitle), message),
    h("section", { class: "clock" }, h("span", { class: "kicker" }, t.clockUpload), big, model),
    h("section", { class: "bar-row" }, bar, h("div", { class: "small" }, pct, h("span", {}, t.keepOpen))),
    stages, result));

  function draw() {
    const p = Math.round(job.progress * 100);
    fill.style.width = `${p}%`;
    bar.setAttribute("aria-valuenow", String(p));
    pct.textContent = `%${p}`;
    message.textContent = leadLine(job, netError);
    const states = stageStates(job);
    stages.replaceChildren(...STAGES.map((s, i) => h("li", { class: states[i]! }, stageIcon(states[i]!), h("span", {}, stageText[s]))));
  }

  // Two clocks (DECISIONS row 18). The big one from the first upload; the small one the job's own time, which
  // runs between polls: the last elapsed_ms from the API plus the local time since it came. Both stop with the job.
  // A 100 ms interval shows the tenths with less battery than requestAnimationFrame on a phone.
  const tick = () => {
    const live = job.status === "queued" || job.status === "running";
    // Never back: a poll can answer a little less than the local count ran ahead between polls.
    const ms = shownMs = Math.max(shownMs, job.elapsed_ms + (live ? performance.now() - seenAt : 0));
    shownBig = clockStart(ctx.capture, { created_at: job.created_at, elapsed_ms: ms });
    const [whole, tenth] = clock(shownBig).split(",");
    big.replaceChildren(...narrowSeps(whole!), h("small", {}, ...narrowSeps(`,${tenth}`))); // the tenths smaller, as in the draft
    model.replaceChildren(...narrowSeps(t.clockModel(clock(ms))));
  };

  draw();
  tick();
  const clockTimer = setInterval(tick, 100);
  const stopPolling = pollJob({
    // At done, `job` is still the last running one, so tick() counts the time since that poll in.
    job, pollMs: ctx.pollMs, getJob: api.getJob, done: (j) => { tick(); ctx.done(j, shownBig); }, back: ctx.back,
    failed: (j) => { job = j; tick(); draw(); showFailed(j); },
    update(next, error) { job = next; netError = error; seenAt = performance.now(); draw(); },
  });
  // Failed in place (MC's processing draft): the error with a diamond, "Fotoğraflara dön" and "Tekrar dene".
  function showFailed(j: Job) {
    const msg = h("p", { class: "msg" }, stageIcon("failed"), h("span", {}, j.error?.message ?? t.unexpectedError));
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
    clearInterval(clockTimer); // the clocks are frozen now
    retry.focus(); // brings the actions into view below the fold, and keyboard users land on them
  }

  return () => { closed = true; stopPolling(); clearInterval(clockTimer); };
}

// The stage icons of the draft: a tick, a half disc, a ring.
const ICONS = {
  done: '<path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  running: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/>',
  waiting: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/>',
  failed: '<path d="M8 1.8l6.2 6.2L8 14.2 1.8 8z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>',
};
function stageIcon(state: keyof typeof ICONS): SVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = ICONS[state]; // fixed markup from this file, never data
  return svg;
}
