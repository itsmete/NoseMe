import { describe, expect, it } from "vitest";
import { hoverDelay, rowState, shownRow, stepFrom, stepLabel, trackFill } from "./tool-row";
import type { Tool } from "./types";

const tool = (over: Partial<Tool>) =>
  ({ id: "x", label: { tr: "X" }, unit: "mm", min: -4, max: 4, step: 0.1, default: 0, ...over }) as Tool;

describe("stepFrom", () => {
  it("moves one button step per press: 0,5 mm, 1°, %10", () => {
    expect(stepFrom(tool({}), 0, 1)).toBe(0.5);
    expect(stepFrom(tool({ unit: "deg", min: -10, max: 10, step: 0.5 }), 2, -1)).toBe(1);
    expect(stepFrom(tool({ unit: "percent", min: 0, max: 100, step: 1 }), 30, 1)).toBe(40);
  });

  it("stops at the end instead of passing it", () => {
    expect(stepFrom(tool({}), 3.8, 1)).toBe(4);
    expect(stepFrom(tool({}), -4, -1)).toBe(-4);
  });

  it("lands on the slider's grid", () => {
    expect(stepFrom(tool({ step: 0.25 }), 0.1, 1)).toBe(0.5);
  });
});

describe("stepLabel", () => {
  it("shows the mm step itself, with the minus sign", () => expect([stepLabel(tool({}), -1), stepLabel(tool({}), 1)]).toEqual(["−0,5 mm", "+0,5 mm"]));
  it("shows one degree for an angle tool, whatever its slider step", () =>
    expect(stepLabel(tool({ unit: "deg", min: -15, max: 15, step: 0.5 }), 1)).toBe("+1°"));
  it("shows ten percent the Turkish way with a sign", () =>
    expect([stepLabel(tool({ unit: "percent", min: 0, max: 100, step: 1 }), -1), stepLabel(tool({ unit: "percent", min: 0, max: 100, step: 1 }), 1)]).toEqual(["−%10", "+%10"]));
});

describe("trackFill", () => {
  it("fills from the no-change mark to the value, on either side", () => {
    expect(trackFill(tool({}), 2)).toEqual({ zero: 50, left: 50, width: 25 });
    expect(trackFill(tool({}), -4)).toEqual({ zero: 50, left: 0, width: 50 });
  });

  it("puts the mark at the tool's default, not at 0", () => {
    expect(trackFill(tool({ unit: "percent", min: 0, max: 100, default: 20 }), 20)).toEqual({ zero: 20, left: 20, width: 0 });
  });
});

// toolRow(...).sync writes these fields to the DOM one to one (the test environment has no DOM).
describe("rowState", () => {
  const t4 = tool({ min: -4, max: 2, default: 0 });
  it("disables the end buttons at min and at max", () => {
    expect(rowState(t4, -4, true)).toMatchObject({ minDisabled: true, maxDisabled: false });
    expect(rowState(t4, 2, true)).toMatchObject({ minDisabled: false, maxDisabled: true });
    expect(rowState(t4, 0.5, true)).toMatchObject({ minDisabled: false, maxDisabled: false });
  });
  it("hides Sıfırla at the default and shows it after a change", () => {
    expect(rowState(t4, 0, true)).toMatchObject({ changed: false, resetHidden: true });
    expect(rowState(t4, -1.5, true)).toMatchObject({ changed: true, resetHidden: false });
  });
  it("sets aria-expanded from open", () => {
    expect(rowState(t4, 0, true).expanded).toBe("true");
    expect(rowState(t4, 0, false).expanded).toBe("false");
  });
});

describe("shownRow", () => {
  it("shows the row under the pointer over the chosen one", () => expect(shownRow("tip_rotation", "dorsal_hump")).toBe("tip_rotation"));
  it("falls back to the chosen row when the pointer is off the list", () => expect(shownRow(null, "dorsal_hump")).toBe("dorsal_hump"));
  it("shows no row before one is chosen or hovered", () => expect(shownRow(null, null)).toBeNull());
});

describe("hoverDelay", () => {
  it("follows the pointer onto a row after 40 ms", () => expect(hoverDelay("dorsal_hump")).toBe(40));
  it("falls back after 160 ms off the list, so crossing a gap does not flicker", () => expect(hoverDelay(null)).toBe(160));
});
