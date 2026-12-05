import { describe, expect, it } from "vitest";
import { meshMismatch, mmFromMeters, writeMeters } from "./mesh";
import type { Tool, ToolsFile } from "./types";

const file = (count: number, indices: number[], weights = indices.map(() => 1)): ToolsFile => ({
  version: "1.0", units: { length: "mm", angle: "deg" }, mesh: { file: "head.glb", vertex_count: count },
  tools: [{ id: "tip_width", indices, weights } as Tool],
});

describe("units", () => {
  it("turns GLB meters into mm: 0.0125 m is 12.5 mm", () => {
    expect(Array.from(mmFromMeters([0.0125, -0.1, 0]))).toEqual([12.5, -100, 0]);
  });

  it("writes mm back as meters into the given buffer", () => {
    const out = new Float32Array(2);
    expect(writeMeters([12.5, -80], out)).toBe(out);
    expect(Array.from(out)).toEqual([Math.fround(0.0125), Math.fround(-0.08)]);
  });
});

describe("meshMismatch", () => {
  it("accepts tools made for this mesh", () => {
    expect(meshMismatch(17, file(17, [0, 16]))).toBe(false);
  });

  it("rejects a different vertex count", () => {
    expect(meshMismatch(18, file(17, [0]))).toBe(true);
  });

  it("rejects an index past the last vertex, even when the counts agree", () => {
    expect(meshMismatch(17, file(17, [3, 17]))).toBe(true);
  });

  it("rejects a tool whose weights do not pair with its indices", () => {
    expect(meshMismatch(17, file(17, [3, 4], [1]))).toBe(true);
  });
});
