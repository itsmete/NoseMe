import { describe, expect, it } from "vitest";
import { formatMeasure, formatRange, summaryParts, trackPlace } from "./measure-panel";

describe("formatMeasure", () => {
  it("uses a decimal comma, a true minus and the unit", () => {
    expect(formatMeasure(120.04, "deg")).toBe("120,0°");
    expect(formatMeasure(-4, "mm")).toBe("−4,0 mm");
    expect(formatMeasure(0.6, "ratio")).toBe("0,60");
  });
});

describe("formatRange", () => {
  it("writes whole-number bands without decimals", () => {
    expect(formatRange([115, 130], "deg")).toBe("115–130°");
  });

  it("keeps two decimals for ratios", () => {
    expect(formatRange([0.55, 0.6], "ratio")).toBe("0,55–0,60");
  });

  it("says 'ile' when the band starts below zero, so a dash never reads as a minus", () => {
    expect(formatRange([-6, -2], "mm")).toBe("−6 ile −2 mm");
    expect(formatRange([-4, 2], "mm")).toBe("−4 ile 2 mm");
  });
});

describe("trackPlace", () => {
  it("puts the band in the middle half when both values are inside it", () => {
    const p = trackPlace([90, 110], 95, 100);
    expect(p.band).toEqual([25, 75]);
    expect(p.before).toBeCloseTo(37.5, 9);
    expect(p.after).toBeCloseTo(50, 9);
  });

  it("widens to hold a value far outside, so the dot never leaves the row", () => {
    const p = trackPlace([90, 110], 100, 200);
    expect(p.after).toBe(100);
    expect(p.band[0]).toBeCloseTo((10 / 120) * 100, 9); // the track now runs 80 to 200
    expect(Math.min(p.before, ...p.band)).toBeGreaterThanOrEqual(0);
  });
});

describe("summaryParts", () => {
  it("leads with after over total, then the words, then the count before", () =>
    expect(summaryParts({ total: 8, after: 3, before: 5 })).toEqual({ big: "3 / 8", text: "ideal aralıkta", before: "Öncesi 5" }));
});
