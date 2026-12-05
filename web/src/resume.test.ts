import { describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { landing, resumeTarget, startScreen } from "./resume";
import type { Capture, Job } from "./types";

const cap = (job_id: string | null) => ({ id: "q3Zt9hVb2kLmN0pQrS1uVw", job_id }) as Capture;
const job = (status: Job["status"]) => ({ id: "Hk2s0Pq9VnB7xYtR4wL1aZ", status }) as Job;
const api = (capture: Capture | Error, j?: Job | Error) => ({
  getCapture: vi.fn(async () => { if (capture instanceof Error) throw capture; return capture; }),
  getJob: vi.fn(async () => { if (j instanceof Error) throw j; return j!; }),
});

describe("resumeTarget", () => {
  it("opens the upload screen when nothing is stored", async () => {
    const a = api(cap(null));
    expect(await resumeTarget(null, a)).toEqual({ screen: "upload", capture: null, forget: false });
    expect(a.getCapture).not.toHaveBeenCalled();
  });

  it.each(["running", "queued"] as const)("follows a %s job on the progress screen", async (status) => {
    const r = await resumeTarget("id", api(cap("j"), job(status)));
    expect(r.screen).toBe("progress");
  });

  it("opens the done screen for a finished job", async () => {
    expect((await resumeTarget("id", api(cap("j"), job("done")))).screen).toBe("done");
  });

  it("returns to the upload screen with the photos and the reason after a failed job", async () => {
    const failed = { ...job("failed"), error: { code: "timeout", stage: null, message: "Model 10 dakikada hazırlanamadı." } } as Job;
    expect(await resumeTarget("id", api(cap("j"), failed))).toEqual({ screen: "upload", capture: cap("j"), forget: false, notice: "Model 10 dakikada hazırlanamadı." });
  });

  it("returns to the upload screen with the photos when the job cannot be read", async () => {
    const r = await resumeTarget("id", api(cap("j"), new ApiError("not_found", "x", 404)));
    expect(r).toEqual({ screen: "upload", capture: cap("j"), forget: false });
  });

  it("shows the photos of a capture that has no job yet", async () => {
    expect(await resumeTarget("id", api(cap(null)))).toEqual({ screen: "upload", capture: cap(null), forget: false });
  });

  it("starts fresh and forgets the id when the capture is gone (404)", async () => {
    expect(await resumeTarget("id", api(new ApiError("not_found", "x", 404)))).toEqual({ screen: "upload", capture: null, forget: true });
  });

  it("offers to try again, with the message, on a network error: the photos may still be on the server", async () => {
    expect(await resumeTarget("id", api(new ApiError("network", "Sunucuya ulaşılamadı.")))).toEqual({ screen: "retry", message: "Sunucuya ulaşılamadı." });
  });
});

describe("landing", () => {
  it("opens home with nothing to resume", () => expect(landing({ capture: null })).toBe("home"));
  it("shows the photos of a resumed capture", () => expect(landing({ capture: cap(null) })).toBe("upload"));
  it("shows a notice on the upload screen", () => expect(landing({ capture: null, notice: "n" })).toBe("upload"));
});

describe("startScreen", () => {
  it("opens the capture guide on a phone with a camera", () => expect(startScreen(true, true)).toBe("capture"));
  it("opens upload on a phone without a camera", () => expect(startScreen(true, false)).toBe("upload"));
  it("opens upload on a laptop with a camera", () => expect(startScreen(false, true)).toBe("upload"));
  it("opens upload on a laptop without one", () => expect(startScreen(false, false)).toBe("upload"));
});
