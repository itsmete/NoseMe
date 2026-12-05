// Progress screen (F18): polls GET /api/v1/jobs/{id} every poll_ms, counts the seconds between polls,
// shows the stage list and the API's Turkish message. docs/API.md 3.3.
import { api } from "./api";
import { clock, h } from "./dom";
import { pollJob } from "./poll";
import { clockStart } from "./prefetch";
import { stageText, t } from "./strings";
import type { Capture, Job } from "./types";
import { STAGES } from "./types";

export interface ProgressCtx {
  pollMs: number;
  job: Job;
  /** The capture, for the big clock from its first upload; null if unknown. */
  capture: Capture | null;
  done(job: Job): void;
  back(message: string): void;
  wipe(): void;
}

export function progressScreen(root: HTMLElement, ctx: ProgressCtx): () => void {
  let job = ctx.job;
  let seenAt = performance.now();
  let netError = "";
  let shownMs = 0;

  const bar = h("div", { class: "bar-fill" });
  const big = h("span", {});
  const model = h("p", { class: "hint" });
  const message = h("p", { class: "message", role: "status" });
  const stages = h("ol", { class: "stages" });
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.progressTitle)),
    h("div", { class: "progress", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100" }, bar),
    message, h("p", { class: "elapsed" }, `${t.clockUpload} `, big), model, stages,
    h("footer", { class: "bar" }, h("button", { class: "ghost danger", onclick: ctx.wipe }, t.deleteAll)),
  );

  function draw() {
    const pct = Math.round(job.progress * 100);
    bar.style.width = `${pct}%`;
    bar.parentElement!.setAttribute("aria-valuenow", String(pct));
    message.textContent = netError || job.message;
    const here = STAGES.indexOf(job.stage!);
    stages.replaceChildren(...STAGES.map((s, i) => {
      const state = job.status === "done" || (here >= 0 && i < here) ? "done" : i === here ? "now" : "";
      return h("li", { class: state }, stageText[s]);
    }));
  }

  // Two clocks (DECISIONS row 18). The big one from the first upload; the small one the job's own time, which
  // runs between polls: the last elapsed_ms from the API plus the local time since it came. Both stop with the job.
  // A 100 ms interval shows the tenths with less battery than requestAnimationFrame on a phone.
  const tick = () => {
    const live = job.status === "queued" || job.status === "running";
    // Never back: a poll can answer a little less than the local count ran ahead between polls.
    const ms = shownMs = Math.max(shownMs, job.elapsed_ms + (live ? performance.now() - seenAt : 0));
    const wall = live ? Date.now() : Date.parse(job.finished_at ?? "") || Date.now();
    big.textContent = clock(clockStart(ctx.capture, { elapsed_ms: ms }, wall));
    model.textContent = t.clockModel(clock(ms));
  };

  draw();
  tick();
  const clockTimer = setInterval(tick, 100);
  const stopPolling = pollJob({
    job, pollMs: ctx.pollMs, getJob: api.getJob, done: ctx.done, back: ctx.back,
    update(next, error) { job = next; netError = error; seenAt = performance.now(); draw(); },
  });
  return () => { stopPolling(); clearInterval(clockTimer); };
}
