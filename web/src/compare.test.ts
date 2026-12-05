import { describe, expect, it } from "vitest";
import { clampSplit, keepInside, labelsShown, layout, paneFov, splitAt, splitKey, stacked } from "./compare";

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

describe("paneFov", () => {
  it("keeps the views.json fov from a 0.8 aspect up", () => {
    expect([paneFov(24, 0.8), paneFov(24, 1), paneFov(24, 1.6)]).toEqual([24, 24, 24]);
  });

  it("keeps the width of a 0.8 pane in view for a narrower pane", () => {
    // 2 * atan(tan(12°) * 0.8 / 0.5) = 2 * atan(0.340091) = 37.5654°
    expect(paneFov(24, 0.5)).toBeCloseTo(37.5654, 3);
  });

  it("keeps the fov before the canvas has a size", () => {
    expect(paneFov(24, 0)).toBe(24);
  });
});

describe("keepInside", () => {
  it("leaves a curtain in the middle where it is", () => {
    expect(keepInside(0.5, 800)).toBe(0.5);
  });

  it("stops 24 px from the left edge", () => {
    // 24 / 800 = 0.03
    expect(keepInside(0, 800)).toBeCloseTo(0.03, 6);
  });

  it("stops 24 px from the right edge", () => {
    // 1 - 24 / 800 = 0.97
    expect(keepInside(1, 800)).toBeCloseTo(0.97, 6);
  });

  it("stays in the middle when the canvas is too narrow to move", () => {
    expect(keepInside(0.1, 40)).toBe(0.5);
  });

  it("stays in the middle before the canvas has a size", () => {
    expect(keepInside(0.1, 0)).toBe(0.5);
  });
});

describe("labelsShown", () => {
  it("shows no label for one head", () => {
    expect(labelsShown("single", 0.5, 800)).toEqual({ before: false, after: false });
  });

  it("shows both labels side by side, whatever the curtain was", () => {
    expect(labelsShown("side", 0.03, 375)).toEqual({ before: true, after: true });
  });

  it("hides the before label when the curtain leaves its side too thin", () => {
    // 0.1 * 800 = 80 px < 96
    expect(labelsShown("curtain", 0.1, 800)).toEqual({ before: false, after: true });
  });

  it("hides the after label when the curtain leaves its side too thin", () => {
    // (1 - 0.9) * 800 = 80 px < 96
    expect(labelsShown("curtain", 0.9, 800)).toEqual({ before: true, after: false });
  });

  it("shows a label that just fits", () => {
    // 0.12 * 800 = 96 px
    expect(labelsShown("curtain", 0.12, 800).before).toBe(true);
  });
});

describe("side by side on a tall stage (#367, drafts/compare.html)", () => {
  it("stacks under a 1,1 : 1 stage: before on top, after below, each the full width", () => {
    const [a, b] = layout("side", 400, 800);
    expect(a!.side).toBe("before");
    expect(a!.viewport).toEqual({ x: 0, y: 400, w: 400, h: 400 }); // GL y from the bottom: the top half
    expect(b!.viewport).toEqual({ x: 0, y: 0, w: 400, h: 400 });
    expect([a!.aspect, b!.aspect]).toEqual([1, 1]);
  });
  it("keeps left and right from 1,1 : 1 up", () => {
    expect(stacked(1100, 1000)).toBe(false);
    expect(stacked(1099, 1000)).toBe(true);
    expect(layout("side", 1100, 1000)[0]!.viewport.w).toBe(550);
  });
  it("gives an odd height's extra pixel to the after pane", () => {
    const [a, b] = layout("side", 300, 801);
    expect([a!.viewport.h, b!.viewport.h, a!.viewport.y]).toEqual([400, 401, 401]);
  });
  it("never stacks the curtain", () => expect(layout("curtain", 400, 800)[0]!.viewport).toEqual({ x: 0, y: 0, w: 400, h: 800 }));
});
