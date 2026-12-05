// Progress screen (F18): polls GET /api/v1/jobs/{id} every poll_ms, counts the seconds between polls,
// shows the stage list and the API's Turkish message. docs/API.md 3.3.
import { api, ApiError } from "./api";
import { clock, h } from "./dom";
import { stageText, t } from "./strings";
import type { Job } from "./types";
import { STAGES } from "./types";

export interface ProgressCtx {
  pollMs: number;
  job: Job;
  done(job: Job): void;
  back(message: string): void;
  wipe(): void;
}

export function progressScreen(root: HTMLElement, ctx: ProgressCtx): () => void {
  let job = ctx.job;
  let seenAt = performance.now();
  let stopped = false;
  let netError = "";

  const bar = h("div", { class: "bar-fill" });
  const time = h("p", { class: "elapsed" });
  const message = h("p", { class: "message", role: "status" });
  const stages = h("ol", { class: "stages" });
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.progressTitle)),
    h("div", { class: "progress", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100" }, bar),
    message, time, stages,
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

  // The clock runs between polls: the last elapsed_ms from the API plus the local time since it came.
  const tick = () => {
    const live = job.status === "queued" || job.status === "running";
    time.textContent = t.elapsed(clock(job.elapsed_ms + (live ? performance.now() - seenAt : 0)));
    if (!stopped) requestAnimationFrame(tick);
  };

  async function poll() {
    while (!stopped) {
      if (job.status === "done") return ctx.done(job);
      if (job.status === "failed") return ctx.back(job.error?.message ?? t.unexpectedError);
      await new Promise((ok) => setTimeout(ok, ctx.pollMs));
      if (stopped) return;
      try {
        job = await api.getJob(job.id);
        seenAt = performance.now();
        netError = "";
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return ctx.back(e.message);
        netError = e instanceof ApiError ? e.message : t.unexpectedError;  // keep polling: the LAN may come back
      }
      draw();
    }
  }

  draw();
  tick();
  poll();
  return () => { stopped = true; };
}
