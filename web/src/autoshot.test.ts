import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { autoStep, HOLD_MS, IDLE, LOCK_MS, reading, rearm, STEADY_DEG, type Act, type Reading } from "./autoshot";

const ok = (yaw = 0): Reading => ({ ok: true, yaw });
const bad: Reading = { ok: false, yaw: 0 };
const lost: Reading = { ok: false, yaw: null };
const face = (yaw: number): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5 });

/** Feeds readings every `step` ms from t = 0 and returns each act. */
function run(readings: Reading[], step = 250): Act[] {
  let state = IDLE;
  return readings.map((r, i) => {
    const next = autoStep(state, r, i * step);
    state = next.state;
    return next.act;
  });
}
const kinds = (acts: Act[]) => acts.map((a) => a.kind);
const shotAt = (acts: Act[], step = 250) => kinds(acts).indexOf("shoot") * step;

describe("autoStep, a good and steady pose", () => {
  it(`shoots once every check has passed for ${HOLD_MS} ms`, () => {
    expect(HOLD_MS).toBe(1500);
    expect(shotAt(run(Array(8).fill(ok())))).toBe(1500);
  });
  it("does not shoot at 800 ms any more", () => expect(kinds(run(Array(4).fill(ok()))).slice(0, 4)).not.toContain("shoot"));
  it("reports when the hold started, for the ring", () => expect(run([bad, ok(), ok()])[2]).toEqual({ kind: "hold", since: 250 }));
  it(`shoots when the head drifts by ${STEADY_DEG}° at most`, () => expect(shotAt(run([0, 1, 2, 3, 2, 1, 0].map(ok)))).toBe(1500));
  it("shoots on a slow phone that reads a frame only every 1600 ms, at the second good reading", () =>
    expect(kinds(run([ok(), ok()], 1600))).toEqual(["hold", "shoot"]));
});

describe("autoStep, breaks in the hold", () => {
  it("starts over after one reading out of the band", () => expect(shotAt(run([ok(), ok(), ok(), bad, ...Array(7).fill(ok())]))).toBe(1000 + 1500));
  it("starts over when the face is lost", () => expect(shotAt(run([ok(), ok(), lost, ...Array(7).fill(ok())]))).toBe(750 + 1500));
  it(`starts over from the frame where the head turned more than ${STEADY_DEG}°`, () => {
    const acts = run([0, 1, 2, 4, 4, 4, 4, 4, 4, 4].map(ok));
    expect(acts[3]).toEqual({ kind: "hold", since: 750 });
    expect(shotAt(acts)).toBe(750 + 1500);
  });
  it("never shoots while a check fails (too close, too far, dark, blurred)", () => expect(kinds(run(Array(20).fill(bad)))).not.toContain("shoot"));
  it("never shoots without a face, on any view: no blind 3-2-1", () => expect(kinds(run(Array(40).fill(lost)))).toEqual(Array(40).fill("wait")));
});

describe("autoStep, the lock", () => {
  it(`takes the same pose again only after ${LOCK_MS} ms plus a new hold`, () => {
    const acts = kinds(run(Array(50).fill(ok()), 100));
    expect(acts.flatMap((k, i) => (k === "shoot" ? [i * 100] : []))).toEqual([HOLD_MS, HOLD_MS + LOCK_MS + HOLD_MS]);
  });
  it("waits after a retake before a new hold starts", () => {
    expect(autoStep(rearm(1000), ok(), 2000).act.kind).toBe("wait");
    expect(autoStep(rearm(1000), ok(), 2500).act).toEqual({ kind: "hold", since: 2500 });
  });
});

describe("reading", () => {
  it("has no yaw and fails when no face is found or the frame could not be read", () => {
    expect(reading({ faceCount: 0 }, true)).toEqual(lost);
    expect(reading(null, true)).toEqual(lost);
  });
  it("passes the screen's checks and the measured yaw through", () => expect(reading(face(-38), true)).toEqual({ ok: true, yaw: -38 }));
});
