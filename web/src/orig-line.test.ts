// "Orijinal çizgi" (design #394): the unedited midline profile.
import { describe, expect, it } from "vitest";
import type { LandmarksFile } from "./measure";
import { originalProfile, savedOrigLine } from "./orig-line";

const file = { version: "1.0", units: "mm", points: {
  nasion: { index: 0, position: [0, 50, 90] }, labrale_superius: { index: 1, position: [0, 0, 100] }, subnasale: { index: 2, position: [0, 10, 105] } } } as LandmarksFile;

describe("the original profile line", () => {
  it("keeps the furthest-out midline point per row, top to bottom, inside the nose's rows", () => {
    const base = [0, 30, 110, 0.5, 30, 112, 5, 30, 130, 0, 20, 115, 0, 90, 140, 0, 30, 60];
    // (0,30,112) beats (0,30,110); x = 5 is off the midline; y = 90 is above nasion + 18; z = 60 is too deep.
    expect(originalProfile(base, file)).toEqual([[0, 30, 112], [0, 20, 115]]);
  });
  it("is off unless switched on in this browser", () => {
    expect(savedOrigLine({ getItem: () => "1" })).toBe(true);
    expect(savedOrigLine({ getItem: () => null })).toBe(false);
    expect(savedOrigLine({ getItem: () => { throw new Error("private"); } })).toBe(false);
  });
});
