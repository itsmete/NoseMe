import { afterEach, describe, expect, it } from "vitest";
import { clockAtDone, editorClock, loadEditorModule, resetEditorModule, stopwatch } from "./prefetch";
import type { Job } from "./types";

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

describe("clockAtDone", () => {
  it("starts from the API's elapsed time of the job", () => {
    expect(clockAtDone({ elapsed_ms: 41_300 } as Job)).toBe(41_300);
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
    const clock = editorClock(job, true, () => now)!;
    now = 1300;
    expect(clock.read()).toBe(9200);
    expect(clock.running).toBe(true);
  });

  it("gives no clock for a done job resumed after a reload", () => {
    expect(editorClock(job, false, () => 0)).toBeUndefined();
  });
});
