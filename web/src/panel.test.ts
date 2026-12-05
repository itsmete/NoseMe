import { describe, expect, it } from "vitest";
import { decimals, formatValue, splitLevels, toolsCheck } from "./panel";
import type { Tool, ToolsFile } from "./types";

const tool = (extra: Partial<Tool> = {}): Tool => ({
  id: "dorsal_hump", label: { tr: "Burun sırtı kemeri" }, level: "core", unit: "mm", min: -4, max: 2, step: 0.1,
  default: 0, reference_view: "right90", symmetric: true, kind: "displace", indices: [0], weights: [1],
  vectors: [[0, 0, 1]], ...extra,
});

describe("decimals", () => {
  it("counts the digits a step needs", () => {
    expect([0.1, 0.5, 1, 0.25, 2, 1e-7].map(decimals)).toEqual([1, 1, 0, 2, 0, 7]);
  });
});

describe("formatValue", () => {
  it("writes mm with a comma, a sign and the step's digits", () => {
    expect(formatValue(tool(), 2)).toBe("+2,0 mm");
    expect(formatValue(tool(), -1.5)).toBe("−1,5 mm");
  });

  it("writes 0 without a sign", () => {
    expect(formatValue(tool(), 0)).toBe("0,0 mm");
  });

  it("writes degrees with the degree sign right after the number", () => {
    expect(formatValue(tool({ unit: "deg", step: 0.5 }), 5)).toBe("+5,0°");
  });

  it("writes percent the Turkish way, sign first, with no plus or minus", () => {
    expect(formatValue(tool({ unit: "percent", step: 1, min: 0, max: 100 }), 40)).toBe("%40");
  });

  it("does not group thousands", () => {
    expect(formatValue(tool({ step: 1 }), 1200)).toBe("+1200 mm");
  });
});

describe("splitLevels", () => {
  it("puts core tools first and keeps tools.json order inside each group", () => {
    const tools = [tool({ id: "radix_height", level: "extra" }), tool({ id: "tip_width" }), tool({ id: "dorsal_hump" })];
    const { core, extra } = splitLevels(tools);
    expect(core.map((t) => t.id)).toEqual(["tip_width", "dorsal_hump"]);
    expect(extra.map((t) => t.id)).toEqual(["radix_height"]);
  });
});

describe("toolsCheck", () => {
  const file = (tools: Tool[], count = 10): ToolsFile =>
    ({ version: "1.0", units: { length: "mm", angle: "deg" }, mesh: { file: "head.glb", vertex_count: count }, tools });

  it("is ok when the tools fit the mesh", () => {
    expect(toolsCheck(10, file([tool()]))).toBe("ok");
  });

  it("is empty when tools.json lists no tools", () => {
    expect(toolsCheck(10, file([]))).toBe("empty");
  });

  it("is mismatch when tools.json was made for another mesh", () => {
    expect(toolsCheck(11, file([tool()]))).toBe("mismatch");
  });
});
