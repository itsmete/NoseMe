import { describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { startOutcome } from "./start";
import { t } from "./strings";
import type { Job } from "./types";

const job = { id: "Hk2s0Pq9VnB7xYtR4wL1aZ", status: "queued" } as Job;
const active = new ApiError("job_active", "Bu fotoğraflar için model zaten hazırlanıyor.", 409, { job_id: job.id });

describe("startOutcome", () => {
  it("follows the new job on success", async () => {
    const api = { startJob: vi.fn().mockResolvedValue(job), getJob: vi.fn() };
    expect(await startOutcome("cap", api)).toEqual({ kind: "job", job });
    expect(api.startJob).toHaveBeenCalledWith("cap");
  });

  it("follows the running job when the API says job_active with its id", async () => {
    const api = { startJob: vi.fn().mockRejectedValue(active), getJob: vi.fn().mockResolvedValue(job) };
    expect(await startOutcome("cap", api)).toEqual({ kind: "job", job });
    expect(api.getJob).toHaveBeenCalledWith(job.id);
  });

  it("shows the message when job_active is answered but the follow-up getJob fails, so the button can be enabled again", async () => {
    const api = { startJob: vi.fn().mockRejectedValue(active), getJob: vi.fn().mockRejectedValue(new ApiError("network", t.networkError)) };
    expect(await startOutcome("cap", api)).toEqual({ kind: "error", message: t.networkError });
  });

  it("says the capture is gone on 404, so the screen can start again (DK code check E)", async () => {
    const api = { startJob: vi.fn().mockRejectedValue(new ApiError("not_found", "Kayıt bulunamadı.", 404)), getJob: vi.fn() };
    expect(await startOutcome("cap", api)).toEqual({ kind: "gone" });
  });

  it("shows the API's message for any other error", async () => {
    const api = { startJob: vi.fn().mockRejectedValue(new ApiError("not_ready", "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin.", 409)), getJob: vi.fn() };
    expect(await startOutcome("cap", api)).toEqual({ kind: "error", message: "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin." });
    expect(api.getJob).not.toHaveBeenCalled();
  });

  it("shows the Turkish fallback when job_active has no job id or the error is not an ApiError", async () => {
    const noId = { startJob: vi.fn().mockRejectedValue(new ApiError("job_active", "m", 409)), getJob: vi.fn() };
    expect(await startOutcome("cap", noId)).toEqual({ kind: "error", message: "m" });
    const odd = { startJob: vi.fn().mockRejectedValue(new Error("boom")), getJob: vi.fn() };
    expect(await startOutcome("cap", odd)).toEqual({ kind: "error", message: t.unexpectedError });
  });
});
