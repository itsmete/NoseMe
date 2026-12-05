import { describe, expect, it, vi } from "vitest";
import { HANDOFF_MS, handOff, retryJob, screenState } from "./progress";
import type { Job } from "./types";

const job = (status: Job["status"], extra: Partial<Job> = {}): Job => ({
  id: "Hk2s0Pq9VnB7xYtR4wL1aZ", capture_id: "q3Zt9hVb2kLmN0pQrS1uVw", status, queue_position: 0, stage: null,
  stage_progress: null, progress: 0, message: "API line", created_at: "2026-12-06T12:31:20+03:00", started_at: null,
  finished_at: null, elapsed_ms: 0, error: null, files: null, ...extra,
});

describe("screenState", () => {
  it("shows the queue position while queued", () => expect(screenState(job("queued", { queue_position: 2 }), "").line).toBe("Sırada bekliyor. Sıranız: 2."));
  it("asks to keep the page open while running, not the API's stage line", () =>
    expect(screenState(job("running", { stage: "fit" }), "").line).toBe("Bu sayfayı kapatmayın. Hazır olunca model açılır."));
  it("asks to keep the page open while queued without a position", () =>
    expect(screenState(job("queued"), "").line).toBe("Bu sayfayı kapatmayın. Hazır olunca model açılır."));
  it("shows a network message first", () => expect(screenState(job("running"), "Bağlantı yok").line).toBe("Bağlantı yok"));
  it("says the model failed, leaves the line empty and hides the bar when failed (the error sits below)", () =>
    expect(screenState(job("failed"), "")).toEqual({ title: "Model hazırlanamadı", line: "", bar: false }));
  it("says the model is ready and opening when done", () =>
    expect(screenState(job("done"), "")).toEqual({ title: "Model hazır", line: "Model açılıyor", bar: false }));
  it("shows the bar while working", () => expect(screenState(job("running"), "").bar).toBe(true));
});

describe("handOff", () => {
  it("opens the editor once, after the head has settled", () => {
    vi.useFakeTimers();
    const open = vi.fn();
    handOff(job("done"), HANDOFF_MS, open);
    vi.advanceTimersByTime(HANDOFF_MS - 1);
    expect(open).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(open).toHaveBeenCalledTimes(1);
    vi.useRealTimers();
  });
  it("does not open the editor when the person left before", () => {
    vi.useFakeTimers();
    const open = vi.fn();
    handOff(job("done"), HANDOFF_MS, open)();
    vi.advanceTimersByTime(HANDOFF_MS);
    expect(open).not.toHaveBeenCalled();
    vi.useRealTimers();
  });
});

describe("retryJob", () => {
  const deps = (start: () => Promise<{ kind: "job"; job: Job } | { kind: "error"; message: string }>, closed = false) => {
    const calls = { restart: [] as Job[], errors: [] as string[] };
    return { calls, d: { start, closed: () => closed, restart: (j: Job) => calls.restart.push(j), showError: (m: string) => calls.errors.push(m) } };
  };
  it("follows the new job", async () => {
    const { calls, d } = deps(async () => ({ kind: "job", job: job("queued") }));
    await retryJob(d);
    expect(calls.restart).toHaveLength(1);
    expect(calls.errors).toEqual([]);
  });
  it("does nothing when the screen was left before the answer came", async () => {
    const { calls, d } = deps(async () => ({ kind: "job", job: job("queued") }), true);
    await retryJob(d);
    expect(calls).toEqual({ restart: [], errors: [] });
  });
  it("shows the message of a failed start so the button can be pressed again", async () => {
    const { calls, d } = deps(async () => ({ kind: "error", message: "Sistem şu an dolu." }));
    await retryJob(d);
    expect(calls).toEqual({ restart: [], errors: ["Sistem şu an dolu."] });
  });
});
