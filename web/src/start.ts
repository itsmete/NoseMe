// What happens when the person presses "Modeli oluştur" (docs/API.md 3.3), as a function with no DOM so it can be tested.
import { ApiError } from "./api";
import { t } from "./strings";
import type { Job } from "./types";

export type StartResult = { kind: "job"; job: Job } | { kind: "error"; message: string } | { kind: "gone" } | { kind: "full"; message: string };

interface StartApi {
  startJob(captureId: string): Promise<Job>;
  getJob(jobId: string): Promise<Job>;
}

/** Starts the job. A double click or a reload answers 409 `job_active`: then the running job is the one to follow. */
export async function startOutcome(captureId: string, api: StartApi): Promise<StartResult> {
  try {
    return { kind: "job", job: await api.startJob(captureId) };
  } catch (e) {
    const err = e instanceof ApiError ? e : null;
    if (err?.code === "not_found") return { kind: "gone" }; // the capture was deleted or expired (DK code check E)
    if (err?.code === "queue_full") return { kind: "full", message: err.message }; // 429: states.html queueFull waits for room
    const jobId = err?.code === "job_active" ? err.params.job_id : undefined;
    if (typeof jobId !== "string") return { kind: "error", message: err?.message ?? t.unexpectedError };
    try {
      return { kind: "job", job: await api.getJob(jobId) };
    } catch (e2) {
      return { kind: "error", message: e2 instanceof ApiError ? e2.message : t.unexpectedError };
    }
  }
}
