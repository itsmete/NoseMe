import { describe, expect, it } from "vitest";
import { canUndo, changes, commit, HISTORY, initial, isUndoKey, preview, reset, restored, setValue, snap, undo } from "./editor-state";
import type { Tool } from "./types";

const tool = (id: string, extra: Partial<Tool> = {}): Tool => ({
  id, label: { tr: id }, level: "core", unit: "mm", min: -4, max: 2, step: 0.1, default: 0,
  reference_view: "right90", symmetric: true, kind: "displace", indices: [0], weights: [1], vectors: [[0, 0, 1]], ...extra,
});
const hump = tool("dorsal_hump");
const rotation = tool("tip_rotation", { unit: "deg", min: -15, max: 15, step: 0.5 });
const tools = [hump, rotation];

describe("snap", () => {
  it("clamps to min and max", () => {
    expect(snap(hump, -9)).toBe(-4);
    expect(snap(hump, 7)).toBe(2);
  });

  it("rounds to the step without float noise: 0.1 + 0.2 gives 0.3, not 0.30000000000000004", () => {
    expect(snap(hump, 0.1 + 0.2)).toBe(0.3);
    expect(snap(rotation, 3.3)).toBe(3.5);
    expect(snap(rotation, -3.2)).toBe(-3);
  });

  it("counts the grid from min, like a range input: min 0.25 step 0.5 gives 0.25, 0.75, ...", () => {
    expect(snap(tool("x", { min: 0.25, max: 5, step: 0.5 }), 0.9)).toBe(0.75);
    expect(snap(tool("x", { min: 0.25, max: 5, step: 0.5 }), 1.1)).toBe(1.25);
  });

  it("never passes a max that is off the grid: 0 to 1 by 0.3 stops at 0.9", () => {
    expect(snap(tool("x", { min: 0, max: 1, step: 0.3 }), 1)).toBe(0.9);
    expect(snap(tool("x", { min: 0, max: 1, step: 0.3 }), 5)).toBe(0.9);
  });
});

describe("initial", () => {
  it("starts every tool at its default with nothing to undo", () => {
    const s = initial([hump, tool("tip_width", { default: 0.5 })]);
    expect(s.values).toEqual({ dorsal_hump: 0, tip_width: 0.5 });
    expect(canUndo(s)).toBe(false);
  });

  it("snaps a default that lies off the grid or out of range", () => {
    expect(initial([tool("x", { default: 9 })]).values.x).toBe(2);
  });
});

describe("restored (DK U: two tools set, then a reload)", () => {
  it("brings the saved values back, with nothing to undo", () => {
    const s = restored(tools, { dorsal_hump: -1.2, tip_rotation: 5 });
    expect(s.values).toEqual({ dorsal_hump: -1.2, tip_rotation: 5 });
    expect(s.committed).toEqual(s.values);
    expect(canUndo(s)).toBe(false);
  });
  it("drops an id the tools no longer have and keeps the default for one the save does not mention", () => {
    expect(restored(tools, { dorsal_hump: -1, old_tool: 9 }).values).toEqual({ dorsal_hump: -1, tip_rotation: 0 });
  });
  it("snaps a saved value off the grid or out of range", () => {
    expect(restored([hump], { dorsal_hump: 9 }).values.dorsal_hump).toBe(2);
  });
  it("with nothing saved, starts at the defaults, same as initial", () => {
    expect(restored(tools, {})).toEqual(initial(tools));
  });
});

describe("a drag is one undo step", () => {
  it("preview moves the value but records nothing; commit records one step", () => {
    let s = initial(tools);
    for (const v of [-0.5, -1, -1.5, -2]) s = preview(s, hump, v);
    expect(s.values.dorsal_hump).toBe(-2);
    expect(s.past).toHaveLength(0);
    s = commit(s);
    expect(s.past).toHaveLength(1);
    expect(undo(s).values.dorsal_hump).toBe(0);
  });

  it("a drag that ends where it started records nothing", () => {
    let s = initial(tools);
    s = commit(preview(preview(s, hump, -1), hump, 0));
    expect(s.past).toHaveLength(0);
    expect(canUndo(s)).toBe(false);
  });

  it("undo during a drag drops the drag and keeps older steps", () => {
    let s = setValue(initial(tools), rotation, 5);
    s = preview(s, hump, -3);
    expect(canUndo(s)).toBe(true);
    s = undo(s);
    expect(s.values).toEqual({ dorsal_hump: 0, tip_rotation: 5 });
    expect(undo(s).values.tip_rotation).toBe(0);
  });
});

describe("undo", () => {
  it("walks back step by step to the start, then does nothing", () => {
    let s = initial(tools);
    s = setValue(s, hump, -1);
    s = setValue(s, rotation, 4);
    s = setValue(s, hump, -2);
    s = undo(s);
    expect(s.values).toEqual({ dorsal_hump: -1, tip_rotation: 4 });
    s = undo(undo(s));
    expect(s.values).toEqual({ dorsal_hump: 0, tip_rotation: 0 });
    expect(canUndo(s)).toBe(false);
    expect(undo(s)).toBe(s);
  });

  it(`keeps the last ${HISTORY} steps and drops older ones`, () => {
    let s = initial([rotation]);
    for (let i = 1; i <= HISTORY + 5; i++) s = setValue(s, rotation, i % 2 ? 1 : 2);
    expect(s.past).toHaveLength(HISTORY);
  });
});

describe("reset", () => {
  it("puts every tool back to its default as one step that undo reverses", () => {
    let s = setValue(setValue(initial(tools), hump, -3), rotation, 10);
    s = reset(s, tools);
    expect(s.values).toEqual({ dorsal_hump: 0, tip_rotation: 0 });
    expect(undo(s).values).toEqual({ dorsal_hump: -3, tip_rotation: 10 });
  });

  it("adds no step when everything is already at its default", () => {
    const s = initial(tools);
    expect(reset(s, tools).past).toHaveLength(0);
  });
});

describe("bad input changes nothing", () => {
  it("ignores an unknown tool and NaN (an empty number field)", () => {
    const s = initial(tools);
    expect(preview(s, undefined, 1)).toBe(s);
    expect(preview(s, tool("nose_length"), 1)).toBe(s);
    expect(preview(s, hump, Number.NaN)).toBe(s);
  });
});

describe("changes", () => {
  it("lists only tools away from their default, in tools.json order, with their unit", () => {
    const s = setValue(setValue(initial(tools), rotation, 5), hump, -2);
    expect(changes(s, tools)).toEqual([
      { id: "dorsal_hump", value: -2, unit: "mm" },
      { id: "tip_rotation", value: 5, unit: "deg" },
    ]);
    expect(changes(initial(tools), tools)).toEqual([]);
  });
});

describe("the undo key", () => {
  const key = (k: string, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }> = {}) =>
    ({ key: k, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, ...mods });
  it("is Ctrl+Z on the page", () => expect(isUndoKey(key("z", { ctrlKey: true }), "body")).toBe(true));
  it("is Cmd+Z on a Mac", () => expect(isUndoKey(key("z", { metaKey: true }), "body")).toBe(true));
  it("is Ctrl+Z with caps lock on", () => expect(isUndoKey(key("Z", { ctrlKey: true }), "body")).toBe(true));
  it("is Ctrl+Z on a slider", () => expect(isUndoKey(key("z", { ctrlKey: true }), "input:range")).toBe(true));
  it("is Ctrl+Z on a button", () => expect(isUndoKey(key("z", { ctrlKey: true }), "button")).toBe(true));
  it("is not a plain z", () => expect(isUndoKey(key("z"), "body")).toBe(false));
  it("is not Ctrl+Shift+Z, as there is no redo", () => expect(isUndoKey(key("Z", { ctrlKey: true, shiftKey: true }), "body")).toBe(false));
  it("is not Ctrl+Y", () => expect(isUndoKey(key("y", { ctrlKey: true }), "body")).toBe(false));
  it("is not Ctrl+Alt+Z", () => expect(isUndoKey(key("z", { ctrlKey: true, altKey: true }), "body")).toBe(false));
  it("is not Ctrl+Z in a text input", () => expect(isUndoKey(key("z", { ctrlKey: true }), "input:text")).toBe(false));
  it("is not Ctrl+Z in a text area", () => expect(isUndoKey(key("z", { ctrlKey: true }), "textarea")).toBe(false));
  it("is not Ctrl+Z in an editable element", () => expect(isUndoKey(key("z", { ctrlKey: true }), "editable")).toBe(false));
});
