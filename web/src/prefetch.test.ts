import { afterEach, describe, expect, it, vi } from "vitest";
import { chipState, clockStart, doneSentence, editorClock, firstUpload, loadEditorModule, resetEditorModule, stopwatch } from "./prefetch";
import type { Capture, Job } from "./types";

type Mod = Awaited<ReturnType<typeof loadEditorModule>>;
const fakeModule = {} as Mod;

afterEach(resetEditorModule);

describe("loadEditorModule", () => {
  it("loads the module only once, however often it is asked", async () => {
    let loads = 0;
    const load = () => { loads++; return Promise.resolve(fakeModule); };
    const a = loadEditorModule(load);
    const b = loadEditorModule(load);
    expect(a).toBe(b);
    expect(await a).toBe(fakeModule);
    expect(loads).toBe(1);
  });

  it("tries again after a failed load", async () => {
    let loads = 0;
    const failing = () => { loads++; return Promise.reject(new Error("offline")); };
    await expect(loadEditorModule(failing)).rejects.toThrow("offline");
    await expect(loadEditorModule(() => { loads++; return Promise.resolve(fakeModule); })).resolves.toBe(fakeModule);
    expect(loads).toBe(2);
  });
});

const at = (iso: string) => Date.parse(iso);
const input = (uploaded_at: string) => ({ type: "image/jpeg", bytes: 1, uploaded_at });

describe("firstUpload", () => {
  it("is the earliest uploaded_at of the capture, whatever the slot order", () => {
    const capture = { inputs: { front: input("2026-12-06T12:31:09+03:00"), right45: input("2026-12-06T12:30:50+03:00"),
      left45: null } } as unknown as Capture;
    expect(firstUpload(capture)).toBe(at("2026-12-06T12:30:50+03:00"));
  });

  it("is null without a capture or without uploads", () => {
    expect(firstUpload(null)).toBeNull();
    expect(firstUpload({ inputs: { front: null } } as unknown as Capture)).toBeNull();
  });
});

// Server stamps: first photo at 12:31:09, job created at 12:31:20 (docs/API.md examples).
const capture = { inputs: { front: input("2026-12-06T12:31:09+03:00") } } as unknown as Capture;
const created = "2026-12-06T12:31:20+03:00";

describe("clockStart", () => {
  it("counts from the first upload to the server's now: created_at plus the job's own time", () => {
    expect(clockStart(capture, { created_at: created, elapsed_ms: 5_100 })).toBe(16_100);
  });

  it("reads the same when the device clock is 30 s ahead: it never uses the device clock", () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(Date.parse(created) + 30_000 + 5_100);
      expect(clockStart(capture, { created_at: created, elapsed_ms: 5_100 })).toBe(16_100);
    } finally {
      vi.useRealTimers();
    }
  });

  it("never runs behind the model clock, and falls back to it without an upload", () => {
    const late = { inputs: { front: input("2026-12-06T12:31:30+03:00") } } as unknown as Capture;
    expect(clockStart(late, { created_at: created, elapsed_ms: 5_100 })).toBe(5_100);
    expect(clockStart(null, { created_at: created, elapsed_ms: 5_100 })).toBe(5_100);
  });
});

describe("chipState", () => {
  it("shows no chip without a clock, as after a reload", () => {
    expect(chipState(undefined)).toBe("none");
  });

  it("is opening while the clock runs and ready once it stopped", () => {
    expect(chipState({ running: true })).toBe("opening");
    expect(chipState({ running: false })).toBe("ready");
  });
});

describe("doneSentence", () => {
  it("gives the seconds with a decimal comma, tenths cut", () => {
    expect(doneSentence(13_190)).toBe("İlk fotoğraftan bu yana 13,1 saniyede hazır.");
  });
});

describe("stopwatch", () => {
  it("runs on from its base", () => {
    let now = 1000;
    const w = stopwatch(40_000, () => now);
    now = 1500;
    expect(w.read()).toBe(40_500);
    expect(w.running).toBe(true);
  });

  it("keeps the value it had when stopped", () => {
    let now = 0;
    const w = stopwatch(40_000, () => now);
    now = 800;
    expect(w.stop()).toBe(40_800);
    now = 5000;
    expect(w.read()).toBe(40_800);
    expect(w.running).toBe(false);
  });

  it("ignores a second stop", () => {
    let now = 0;
    const w = stopwatch(0, () => now);
    now = 100;
    w.stop();
    now = 900;
    expect(w.stop()).toBe(100);
  });
});

describe("editorClock", () => {
  const job = { id: "J", status: "done", elapsed_ms: 8000 } as Job;

  it("runs on from the job's time when the job was just seen finishing", () => {
    let now = 100;
    const clock = editorClock(job, true, null, () => now)!;
    now = 1300;
    expect(clock.read()).toBe(9200);
    expect(clock.running).toBe(true);
  });

  it("starts from the first upload when it knows it", () => {
    expect(editorClock({ ...job, created_at: created, elapsed_ms: 5_100 }, true, capture, () => 0)!.read()).toBe(16_100);
  });

  it("never starts below what the progress screen showed, when done was seen 400 ms after finished_at", () => {
    // Frozen at finished_at: 16,1 s since the upload. The progress screen ran on to 16,5 s before its poll saw done.
    const done = { ...job, created_at: created, elapsed_ms: 5_100 };
    expect(editorClock(done, true, capture, () => 0, 16_500)!.read()).toBe(16_500);
    expect(editorClock(done, true, capture, () => 0, 15_000)!.read()).toBe(16_100);
  });

  it("gives no clock for a done job resumed after a reload", () => {
    expect(editorClock(job, false, null, () => 0)).toBeUndefined();
  });
});
