import { afterEach, describe, expect, it } from "vitest";
import { clockStart, doneSentence, editorClock, firstUpload, loadEditorModule, resetEditorModule, sinceUpload, stopwatch } from "./prefetch";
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

describe("sinceUpload", () => {
  it("counts from the first upload", () => {
    expect(sinceUpload(1000, 17_100, 5_100)).toBe(16_100);
  });

  it("never runs behind the model clock, when the server's clock is set differently", () => {
    expect(sinceUpload(10_000, 12_000, 5_100)).toBe(5_100);
  });

  it("falls back to the model time without an upload time", () => {
    expect(sinceUpload(null, 99_999, 5_100)).toBe(5_100);
  });
});

describe("clockStart", () => {
  it("is the one start: from the capture's first upload, given the job's own time", () => {
    const capture = { inputs: { front: input("1970-01-01T00:00:01Z") } } as unknown as Capture;
    expect(clockStart(capture, { elapsed_ms: 5_100 }, 17_100)).toBe(16_100);
    expect(clockStart(null, { elapsed_ms: 5_100 }, 17_100)).toBe(5_100);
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
    const capture = { inputs: { front: input("1970-01-01T00:00:01Z") } } as unknown as Capture;
    expect(editorClock(job, true, capture, () => 0, 17_100)!.read()).toBe(16_100);
  });

  it("gives no clock for a done job resumed after a reload", () => {
    expect(editorClock(job, false, null, () => 0)).toBeUndefined();
  });
});
