import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { pollJob } from "./poll";
import { t } from "./strings";
import type { Job } from "./types";

const job = (status: Job["status"], extra: Partial<Job> = {}): Job => ({
  id: "Hk2s0Pq9VnB7xYtR4wL1aZ", capture_id: "q3Zt9hVb2kLmN0pQrS1uVw", status, queue_position: 0, stage: null,
  stage_progress: null, progress: 0, message: "", created_at: "2026-12-06T12:31:20+03:00", started_at: null,
  finished_at: null, elapsed_ms: 0, error: null, files: null, ...extra,
});

function start(getJob: (id: string) => Promise<Job>, first = job("running")) {
  const calls = { done: vi.fn(), failed: vi.fn(), back: vi.fn(), update: vi.fn() };
  const stop = pollJob({ job: first, pollMs: 500, getJob, ...calls });
  return { ...calls, stop };
}
const tick = (ms = 500) => vi.advanceTimersByTimeAsync(ms);

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe("pollJob", () => {
  it("calls done once when the job turns done, and stops polling", async () => {
    const getJob = vi.fn().mockResolvedValueOnce(job("running")).mockResolvedValue(job("done"));
    const p = start(getJob);
    await tick(); await tick(); await tick(2000);
    expect(p.done).toHaveBeenCalledTimes(1);
    expect(p.done).toHaveBeenCalledWith(expect.objectContaining({ status: "done" }));
    expect(getJob).toHaveBeenCalledTimes(2);
  });

  it("hands a failed job to the screen once and stops, without going back", async () => {
    const failed = job("failed", { error: { code: "reconstruction_failed", stage: "fit", message: "Kafa modeli oturtulamadı." } });
    const getJob = vi.fn().mockResolvedValue(failed);
    const p = start(getJob);
    await tick(); await tick(2000);
    expect(p.failed).toHaveBeenCalledTimes(1);
    expect(p.failed).toHaveBeenCalledWith(expect.objectContaining({ status: "failed" }));
    expect(p.back).not.toHaveBeenCalled();
    expect(getJob).toHaveBeenCalledTimes(1);
  });

  it("goes back with the message when the job is gone (404 not_found)", async () => {
    const p = start(vi.fn().mockRejectedValue(new ApiError("not_found", "Kayıt bulunamadı.", 404)));
    await tick();
    expect(p.back).toHaveBeenCalledWith("Kayıt bulunamadı.");
  });

  it("does not go back when it was stopped while the 404 was on its way (DK code check F)", async () => {
    let fail = (_: unknown) => {};
    const p = start(() => new Promise((_, no) => { fail = no; }));
    await tick();
    p.stop();
    fail(new ApiError("not_found", "Kayıt bulunamadı.", 404));
    await tick();
    expect(p.back).not.toHaveBeenCalled();
  });

  it("keeps polling after a network error, clears the message, and still reaches done", async () => {
    const getJob = vi.fn()
      .mockRejectedValueOnce(new ApiError("network", t.networkError))
      .mockResolvedValueOnce(job("running"))
      .mockResolvedValue(job("done"));
    const p = start(getJob);
    await tick();
    expect(p.update).toHaveBeenLastCalledWith(expect.anything(), t.networkError);
    await tick();
    expect(p.update).toHaveBeenLastCalledWith(expect.anything(), "");
    await tick(); await tick();
    expect(p.done).toHaveBeenCalledTimes(1);
    expect(p.back).not.toHaveBeenCalled();
  });

  it("asks nothing more after it is stopped", async () => {
    const getJob = vi.fn().mockResolvedValue(job("running"));
    const p = start(getJob);
    await tick();
    expect(getJob).toHaveBeenCalledTimes(1);
    p.stop();
    await tick(5000);
    expect(getJob).toHaveBeenCalledTimes(1);
  });

  it("does not poll again when it starts with a finished job", async () => {
    const getJob = vi.fn();
    const p = start(getJob, job("done"));
    await tick(2000);
    expect(p.done).toHaveBeenCalledTimes(1);
    expect(getJob).not.toHaveBeenCalled();
  });
});
