import { describe, expect, it } from "vitest";
import { clampSplit, layout, splitAt, splitKey } from "./compare";

describe("layout", () => {
  it("draws only the edited head over the whole canvas in single mode", () => {
    expect(layout("single", 800, 600)).toEqual([
      { side: "after", viewport: { x: 0, y: 0, w: 800, h: 600 }, scissor: { x: 0, y: 0, w: 800, h: 600 }, aspect: 800 / 600 },
    ]);
  });

  it("puts before in the left half and after in the right half side by side", () => {
    const [a, b] = layout("side", 800, 600);
    expect(a.side).toBe("before");
    expect(a.viewport).toEqual({ x: 0, y: 0, w: 400, h: 600 });
    expect(b.side).toBe("after");
    expect(b.viewport).toEqual({ x: 400, y: 0, w: 400, h: 600 });
  });

  it("gives each half its own aspect so the head is not squeezed", () => {
    const [a, b] = layout("side", 800, 600);
    expect(a.aspect).toBeCloseTo(400 / 600, 10);
    expect(b.aspect).toBeCloseTo(400 / 600, 10);
  });

  it("leaves no pixel column out when the width is odd", () => {
    const [a, b] = layout("side", 801, 600);
    expect(a.viewport.w + b.viewport.w).toBe(801);
    expect(b.viewport.x).toBe(a.viewport.w);
  });

  it("draws both sides of the curtain with the full view and the same camera", () => {
    const [a, b] = layout("curtain", 800, 600, 0.25);
    expect(a.viewport).toEqual({ x: 0, y: 0, w: 800, h: 600 });
    expect(b.viewport).toEqual(a.viewport);
    expect(a.aspect).toBe(b.aspect);
  });

  it("clips before to the left of the curtain line and after to the right", () => {
    const [a, b] = layout("curtain", 800, 600, 0.25);
    expect(a).toMatchObject({ side: "before", scissor: { x: 0, w: 200 } });
    expect(b).toMatchObject({ side: "after", scissor: { x: 200, w: 600 } });
  });

  it("shows only after with the curtain at the left edge", () => {
    const [a, b] = layout("curtain", 800, 600, 0);
    expect(a.scissor.w).toBe(0);
    expect(b.scissor).toEqual({ x: 0, y: 0, w: 800, h: 600 });
  });
});

describe("clampSplit", () => {
  it("keeps the line inside the canvas", () => {
    expect(clampSplit(-0.2)).toBe(0);
    expect(clampSplit(1.3)).toBe(1);
  });

  it("puts a broken value back in the middle", () => {
    expect(clampSplit(Number.NaN)).toBe(0.5);
  });
});

describe("splitAt", () => {
  it("is the pointer's fraction of the element width", () => {
    expect(splitAt(300, 100, 800)).toBe(0.25);
  });

  it("stops at the edges when the pointer leaves the element", () => {
    expect(splitAt(50, 100, 800)).toBe(0);
    expect(splitAt(1000, 100, 800)).toBe(1);
  });

  it("stays in the middle for an element with no width yet", () => {
    expect(splitAt(300, 100, 0)).toBe(0.5);
  });
});

describe("splitKey", () => {
  it("moves 5 % with the arrows", () => {
    expect(splitKey(0.5, "ArrowRight")).toBeCloseTo(0.55, 10);
    expect(splitKey(0.5, "ArrowLeft")).toBeCloseTo(0.45, 10);
  });

  it("moves 1 % with Shift", () => {
    expect(splitKey(0.5, "ArrowRight", true)).toBeCloseTo(0.51, 10);
  });

  it("goes to the edges with Home and End", () => {
    expect(splitKey(0.5, "Home")).toBe(0);
    expect(splitKey(0.5, "End")).toBe(1);
  });

  it("does not pass the edge", () => {
    expect(splitKey(0.98, "ArrowRight")).toBe(1);
  });

  it("ignores other keys", () => {
    expect(splitKey(0.5, "a")).toBeNull();
  });
});
