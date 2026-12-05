import { describe, expect, it } from "vitest";
import { leadLine, retryJob, stageStates } from "./progress";
import type { Job } from "./types";

const job = (status: Job["status"], extra: Partial<Job> = {}): Job => ({
  id: "Hk2s0Pq9VnB7xYtR4wL1aZ", capture_id: "q3Zt9hVb2kLmN0pQrS1uVw", status, queue_position: 0, stage: null,
  stage_progress: null, progress: 0, message: "API line", created_at: "2026-12-06T12:31:20+03:00", started_at: null,
  finished_at: null, elapsed_ms: 0, error: null, files: null, ...extra,
});

describe("leadLine", () => {
  it("shows the queue position while queued", () => expect(leadLine(job("queued", { queue_position: 2 }), "")).toBe("Sırada bekliyor. Sıranız: 2."));
  it("shows the API's line while running", () => expect(leadLine(job("running", { stage: "fit" }), "")).toBe("API line"));
  it("leaves the line empty when failed (the error sits below)", () => expect(leadLine(job("failed"), "")).toBe(""));
  it("shows a network message first", () => expect(leadLine(job("running"), "Bağlantı yok")).toBe("Bağlantı yok"));
});

describe("stageStates", () => {
  it("marks earlier stages done, the current one running, the rest waiting", () => {
    expect(stageStates(job("running", { stage: "fit" })).slice(0, 4)).toEqual(["done", "done", "running", "waiting"]);
  });
  it("marks the stage that failed", () => {
    expect(stageStates(job("failed", { stage: "nose" }))[3]).toBe("failed");
  });
  it("marks every stage done when the job is done", () => {
    expect(stageStates(job("done")).every((s) => s === "done")).toBe(true);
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
