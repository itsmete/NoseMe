// The poll loop of the progress screen, without any DOM so it can be tested. docs/API.md 3.3.
import { ApiError } from "./api";
import { t } from "./strings";
import type { Job } from "./types";

export interface PollOptions {
  job: Job;
  pollMs: number;
  getJob(id: string): Promise<Job>;
  /** After every poll: the newest job, and a message to show while the network is down ("" when fine). */
  update(job: Job, netError: string): void;
  done(job: Job): void;
  /** The job failed: the screen shows its error in place (MC's processing draft). */
  failed(job: Job): void;
  /** The job is gone (404): back to the photos with this message. */
  back(message: string): void;
}

/** Polls until the job is done or failed. Returns the function that stops it. */
export function pollJob(o: PollOptions): () => void {
  let job = o.job;
  let stopped = false;
  (async () => {
    while (!stopped) {
      if (job.status === "done") return o.done(job);
      if (job.status === "failed") return o.failed(job);
      await new Promise((ok) => setTimeout(ok, o.pollMs));
      if (stopped) return;
      let netError = "";
      try {
        job = await o.getJob(job.id);
      } catch (e) {
        if (e instanceof ApiError && e.code === "not_found") return stopped ? undefined : o.back(e.message); // left meanwhile: nothing (DK F)
        netError = e instanceof ApiError ? e.message : t.unexpectedError; // keep polling: the LAN may come back
      }
      if (stopped) return;
      o.update(job, netError);
    }
  })();
  return () => { stopped = true; };
}
