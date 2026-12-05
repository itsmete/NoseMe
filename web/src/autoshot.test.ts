import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { autoStep, COUNT_MS, HOLD_MS, IDLE, LOCK_MS, reading, SIDE_MEMORY_MS, type Act, type Reading } from "./autoshot";

const ok: Reading = { ok: true, lost: false, side: false };
const bad: Reading = { ok: false, lost: false, side: false };
const lost: Reading = { ok: false, lost: true, side: false };
const side: Reading = { ok: false, lost: false, side: true };
const face = (yaw: number): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5 });

/** Feeds readings every `step` ms from t = 0 and returns each act. */
function run(readings: Reading[], step = 200, profile = false): Act[] {
  let state = IDLE;
  return readings.map((r, i) => {
    const next = autoStep(state, r, i * step, profile);
    state = next.state;
    return next.act;
  });
}
const kinds = (acts: Act[]) => acts.map((a) => a.kind);

describe("autoStep, a steady pose", () => {
  it(`shoots once every check has passed for ${HOLD_MS} ms`, () =>
    expect(kinds(run([ok, ok, ok, ok, ok]))).toEqual(["hold", "hold", "hold", "hold", "shoot"]));
  it("reports when the hold started, for the countdown ring", () => expect(run([bad, ok, ok])[2]).toEqual({ kind: "hold", since: 200 }));
  it("starts over after one wobble out of the band", () =>
    expect(kinds(run([ok, ok, ok, bad, ok, ok, ok, ok, ok]))).toEqual(["hold", "hold", "hold", "wait", "hold", "hold", "hold", "hold", "shoot"]));
  it("starts over when the face is lost", () => expect(kinds(run([ok, ok, ok, lost, ok]))).toEqual(["hold", "hold", "hold", "wait", "hold"]));
  it("never shoots while a check fails (too close, too far, dark)", () => expect(kinds(run(Array(20).fill(bad)))).not.toContain("shoot"));
  it("shoots on a slow phone that reads a frame only every 900 ms, at the second good reading", () =>
    expect(kinds(run([ok, ok], 900))).toEqual(["hold", "shoot"]));
});

describe("autoStep, the lock after a shot", () => {
  it(`takes the same pose again only after ${LOCK_MS} ms plus a new hold`, () => {
    const acts = kinds(run(Array(40).fill(ok), 100));
    const shots = acts.flatMap((k, i) => (k === "shoot" ? [i * 100] : []));
    expect(shots).toEqual([HOLD_MS, HOLD_MS + LOCK_MS + HOLD_MS]);
  });
});

describe("autoStep, a profile MediaPipe cannot read", () => {
  it("counts 3-2-1 and shoots when the face is lost right after turning to the side", () => {
    const acts = run([side, side, ...Array(16).fill(lost)], 200, true);
    expect(acts[2]).toEqual({ kind: "count", left: 3 });
    expect(acts[8]).toEqual({ kind: "count", left: 2 }); // 1200 ms into the count
    expect(kinds(acts).indexOf("shoot")).toBe(2 + COUNT_MS / 200);
  });
  it("does not count on the front or 45° views", () => expect(kinds(run([side, ...Array(20).fill(lost)], 200, false))).not.toContain("count"));
  it("does not count when the face was never seen turning that way", () =>
    expect(kinds(run([bad, ...Array(20).fill(lost)], 200, true))).not.toContain("count"));
  it(`does not count when the side was seen more than ${SIDE_MEMORY_MS} ms ago`, () =>
    expect(kinds(run([side, ...Array(30).fill(bad), lost], 200, true)).at(-1)).toBe("wait"));
  it("stops the count when the face comes back short of the profile", () =>
    expect(kinds(run([side, lost, lost, side, lost], 200, true))).toEqual(["wait", "count", "count", "wait", "count"]));
  it("holds normally when the profile is read inside its band", () =>
    expect(kinds(run([side, lost, ok, ok, ok, ok, ok], 200, true))).toEqual(["wait", "count", "hold", "hold", "hold", "hold", "shoot"]));
});

describe("reading", () => {
  it("is lost when no face is found or the frame could not be read", () => {
    expect(reading({ faceCount: 0 }, "right90", false)).toEqual(lost);
    expect(reading(null, "front", false)).toEqual(lost);
  });
  it("sees the side for right views at a negative yaw of 25° or more", () => {
    expect(reading(face(-40), "right90", false).side).toBe(true);
    expect(reading(face(-20), "right90", false).side).toBe(false);
    expect(reading(face(40), "right90", false).side).toBe(false);
  });
  it("sees the side for left views at a positive yaw", () => expect(reading(face(55), "left90", false).side).toBe(true));
  it("never sees a side for the front", () => expect(reading(face(-40), "front", false).side).toBe(false));
  it("passes the screen's own checks through", () => expect(reading(face(0), "front", true).ok).toBe(true));
});
