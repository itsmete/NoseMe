// The ideal band on the open slider (design #394).
import { describe, expect, it } from "vitest";
import { BAND_STEPS, bandScores, pickBand } from "./ideal-band";
import type { Tool } from "./types";

const tool = { id: "a", min: -12, max: 12, step: 1 } as Tool; // one sample per whole value
const scores = (best: number[]) => Array.from({ length: BAND_STEPS + 1 }, (_, i) => (best.includes(i) ? 3 : 1));

describe("the ideal band", () => {
  it("takes the stretch that holds the value, and says the value is in it", () =>
    expect(pickBand(scores([2, 3, 4, 15, 16]), tool, -9)).toEqual({ from: 2, to: 4, on: true, best: 3 }));
  it("else the longest stretch", () =>
    expect(pickBand(scores([2, 3, 4, 15, 16]), tool, 0)).toEqual({ from: 2, to: 4, on: false, best: 3 }));
  it("shows nothing when every value is as good", () => expect(pickBand(scores([]).map(() => 2), tool, 0)).toBeNull());
  it("samples the tool's range with the others as they are", () => {
    const seen: number[] = [];
    bandScores(tool, { a: 5, b: 1 }, (v) => { seen.push(v.a!); expect(v.b).toBe(1); return {}; }, "general");
    expect([seen.length, seen[0], seen.at(-1)]).toEqual([BAND_STEPS + 1, -12, 12]);
  });
});
