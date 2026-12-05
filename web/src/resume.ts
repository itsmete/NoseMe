// What to show when the page opens (docs/API.md 3.2: `job_id` lets the web app resume after a reload).
// A function with no DOM so each case can be tested.
import { ApiError } from "./api";
import type { Capture, Job } from "./types";

export type Resume =
  | { screen: "upload"; capture: Capture | null; forget: boolean }
  | { screen: "progress" | "done"; capture: Capture; job: Job };

interface ResumeApi {
  getCapture(id: string): Promise<Capture>;
  getJob(id: string): Promise<Job>;
}

/** `id` is the capture id kept in this tab's sessionStorage, or null. `forget` tells the caller to remove it. */
export async function resumeTarget(id: string | null, api: ResumeApi): Promise<Resume> {
  if (!id) return { screen: "upload", capture: null, forget: false };
  let capture: Capture;
  try {
    capture = await api.getCapture(id);
  } catch (e) {
    // Deleted or expired: start fresh and forget the id. Any other error (a LAN blip): start fresh, keep the id.
    return { screen: "upload", capture: null, forget: e instanceof ApiError && e.code === "not_found" };
  }
  if (!capture.job_id) return { screen: "upload", capture, forget: false };
  try {
    const job = await api.getJob(capture.job_id);
    if (job.status === "done") return { screen: "done", capture, job };
    if (job.status !== "failed") return { screen: "progress", capture, job }; // queued or running
  } catch {
    // The job is gone or cannot be read: the photos are still there, so show them.
  }
  return { screen: "upload", capture, forget: false };
}
