// Hazır stiller (design #394).
import { describe, expect, it } from "vitest";
import { PRESETS, presetOn, presetTarget, usablePresets } from "./presets";
import type { Tool } from "./types";

const tool = (id: string, min = -5, max = 5) => ({ id, min, max, step: 0.1 }) as Tool;

describe("Hazır stiller", () => {
  it("uses the draft's four presets", () => expect(PRESETS.map(([id]) => id)).toEqual(["straight", "lifted", "refined", "smaller"]));
  it("keeps only the tools this head has, in their range, and drops a preset with none", () => {
    const tools = [tool("dorsal_hump", -4, 2), tool("tip_rotation", -15, 15), tool("tip_projection", -1, 4)];
    expect(usablePresets(tools)).toEqual([
      ["straight", { dorsal_hump: -1.5 }],
      ["lifted", { tip_rotation: 6 }],
      ["smaller", { tip_projection: -1, dorsal_hump: -1 }],
    ]);
  });
  it("shows pressed only while every tool sits on its value", () => {
    expect(presetOn({ a: 1, b: 2 }, { a: 1 })).toBe(true);
    expect(presetOn({ a: 1.1 }, { a: 1 })).toBe(false);
  });
  it("glides there and remembers where it was; pressed again, glides back", () => {
    const go = presetTarget({ a: 0.5, b: 3 }, { a: -1.5 }, false, undefined);
    expect(go).toEqual({ to: { a: -1.5, b: 3 }, from: { a: 0.5 } });
    expect(presetTarget({ a: -1.5, b: 3 }, { a: -1.5 }, true, go.from)).toEqual({ to: { a: 0.5, b: 3 } });
    expect(presetTarget({ a: -1.5 }, { a: -1.5 }, true, undefined)).toEqual({ to: { a: 0 } }); // nothing kept: back to 0
  });
});
