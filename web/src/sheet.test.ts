// Sheet layout and the error path: drawing needs WebGL and is checked by hand.
import { describe, expect, it } from "vitest";
import { MEASURES } from "./measure";
import { backdropTone, CELL_ASPECT, PAGE, sheetChanges, sheetLayout, sheetOrError } from "./sheet";
import { t } from "./strings";
import type { Tool } from "./types";

describe("sheetChanges", () => {
  const tool = (id: string, tr: string, unit: Tool["unit"], step: number) => ({ id, label: { tr }, unit, step }) as Tool;
  const tools = [tool("dorsal_hump", "Burun sırtı kemeri", "mm", 0.1), tool("tip_rotation", "Burun ucu kalkıklığı", "deg", 1)];

  it("writes one row per change: the label, the verb of its direction and the value in its unit", () => {
    expect(sheetChanges([{ id: "dorsal_hump", value: -2 }, { id: "tip_rotation", value: 5 }], tools)).toEqual([
      { name: "Burun sırtı kemeri", verb: "Azalt", value: "−2,0 mm" },
      { name: "Burun ucu kalkıklığı", verb: "Kaldır", value: "+5°" }]);
  });

  it("is empty when nothing changed", () => {
    expect(sheetChanges([], tools)).toEqual([]);
  });

  it("skips a change for a tool it does not know", () => {
    expect(sheetChanges([{ id: "nope", value: 1 }], tools)).toEqual([]);
  });

  it("leaves the verb empty for a tool without direction words", () => expect(sheetChanges([{ id: "x", value: 1 }], [tool("x", "Yeni", "mm", 0.1)])[0].verb).toBe(""));
});

const overlap = (a: { x: number; y: number; w: number; h: number }, b: typeof a) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

describe("sheetLayout", () => {
  const L = sheetLayout(6);

  it("is an A4 landscape page", () => {
    expect(PAGE).toEqual({ w: 297, h: 210 });
  });

  it("has a before and an after cell for each of the 6 views", () => {
    expect(L.cells).toHaveLength(12);
    for (let v = 0; v < 6; v++) {
      expect(L.cells.filter((c) => c.view === v).map((c) => c.side).sort()).toEqual(["after", "before"]);
    }
  });

  it("puts before in the top row and after in the bottom row", () => {
    const top = L.cells.filter((c) => c.side === "before").map((c) => c.rect.y);
    const bottom = L.cells.filter((c) => c.side === "after").map((c) => c.rect.y);
    expect(new Set(top).size).toBe(1);
    expect(new Set(bottom).size).toBe(1);
    expect(bottom[0]).toBeGreaterThan(top[0]);
  });

  it("keeps before and after of one view in the same column, the same size", () => {
    for (let v = 0; v < 6; v++) {
      const [a, b] = L.cells.filter((c) => c.view === v);
      expect(a.rect.x).toBe(b.rect.x);
      expect([a.rect.w, a.rect.h]).toEqual([b.rect.w, b.rect.h]);
    }
  });

  it("draws cells of the draft's 420:520", () => {
    for (const c of L.cells) expect(c.rect.w / c.rect.h).toBeCloseTo(CELL_ASPECT, 9);
    expect(CELL_ASPECT).toBeCloseTo(420 / 520, 9);
  });

  it("never overlaps two cells", () => {
    for (let i = 0; i < L.cells.length; i++)
      for (let j = i + 1; j < L.cells.length; j++) expect(overlap(L.cells[i].rect, L.cells[j].rect)).toBe(false);
  });

  it("keeps every cell inside the page margins", () => {
    for (const c of L.cells) {
      expect(c.rect.x).toBeGreaterThanOrEqual(L.pad.x);
      expect(c.rect.x + c.rect.w).toBeLessThanOrEqual(PAGE.w - L.pad.x + 1e-9);
      expect(c.rect.y).toBeGreaterThan(L.pad.top);
    }
  });

  it("puts each view name over its own column", () => {
    L.columns.forEach((col, v) => {
      const cell = L.cells.find((c) => c.view === v)!.rect;
      expect(col.x).toBeCloseTo(cell.x + cell.w / 2, 9);
      expect(col.y).toBeLessThan(cell.y);
    });
  });

  it("puts the changes and the measures side by side below the grid", () => {
    const lowest = Math.max(...L.cells.map((c) => c.rect.y + c.rect.h));
    expect(L.changes.y).toBeGreaterThan(lowest);
    expect(L.measures.y).toBe(L.changes.y);
    expect(L.measures.x).toBeGreaterThan(L.changes.x + L.changes.w);
    expect(L.measures.x + L.measures.w).toBeCloseTo(PAGE.w - L.pad.x, 9);
  });

  it("fits the measure table (header and all 8 measures) and a line for each of the 12 tools above the footer", () => {
    expect(L.rowsFit).toBeGreaterThanOrEqual(MEASURES.length + 1);
    expect(L.changes.top + 12 * L.changeRow(12)).toBeLessThanOrEqual(L.changes.bottom + 1e-9);
    expect(L.changeRow(12)).toBeGreaterThanOrEqual(14 * 25.4 / 96); // still a 14 px line
    expect([L.changeRow(0), L.changeRow(L.rowsFit)]).toEqual([5, 5]); // the draft's 5 mm while they fit
  });

  it("puts the disclaimer last, inside the page", () => {
    expect(L.footer.y).toBeGreaterThan(L.changes.y);
    expect(L.footer.y).toBeLessThan(PAGE.h);
  });

  it("ends the disclaimer with the measures sentence", () => {
    expect(t.sheetFooter.endsWith("Ölçümler modelden alınmıştır.")).toBe(true);
  });
});

describe("sheetOrError", () => {
  it("gives the canvas when drawing works", () => {
    const canvas = {} as HTMLCanvasElement;
    expect(sheetOrError(() => canvas)).toBe(canvas);
  });

  it("gives the error message instead of throwing when drawing fails", () => {
    expect(sheetOrError(() => { throw new Error("context lost"); })).toBe(t.unexpectedError);
  });
});

describe("the tone around a render in its cell", () => {
  it("takes the lightest corner, so hair in one corner (the right profile) never fills the cell in black", () =>
    expect(backdropTone([[20, 18, 16], [238, 240, 243], [60, 50, 45], [238, 240, 243]])).toEqual([238, 240, 243]));
  it("is the backdrop itself when every corner shows it", () =>
    expect(backdropTone([[238, 240, 243], [238, 240, 243], [238, 240, 243], [238, 240, 243]])).toEqual([238, 240, 243]));
});
