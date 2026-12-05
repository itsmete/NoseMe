// Sheet layout and the error path: drawing needs WebGL and is checked by hand.
import { describe, expect, it } from "vitest";
import { CELL, sheetLayout, sheetNotes, sheetOrError } from "./sheet";
import { t } from "./strings";
import type { Tool } from "./types";

describe("sheetNotes", () => {
  const tool = (id: string, tr: string, unit: Tool["unit"], step: number) => ({ id, label: { tr }, unit, step }) as Tool;
  const tools = [tool("dorsal_hump", "Burun sırtı kemeri", "mm", 0.1), tool("tip_rotation", "Burun ucu kalkıklığı", "deg", 1)];

  it("writes one line per change with the label and the value in its unit", () => {
    expect(sheetNotes([{ id: "dorsal_hump", value: -2 }, { id: "tip_rotation", value: 5 }], tools))
      .toEqual(["Burun sırtı kemeri: −2,0 mm", "Burun ucu kalkıklığı: +5°"]);
  });

  it("is empty when nothing changed", () => {
    expect(sheetNotes([], tools)).toEqual([]);
  });

  it("skips a change for a tool it does not know", () => {
    expect(sheetNotes([{ id: "nope", value: 1 }], tools)).toEqual([]);
  });
});

const overlap = (a: { x: number; y: number; w: number; h: number }, b: typeof a) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

describe("sheetLayout", () => {
  const L = sheetLayout(6, 3);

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

  it("draws square cells of the set size", () => {
    expect(L.cells.every((c) => c.rect.w === CELL && c.rect.h === CELL)).toBe(true);
  });

  it("never overlaps two cells", () => {
    for (let i = 0; i < L.cells.length; i++)
      for (let j = i + 1; j < L.cells.length; j++) expect(overlap(L.cells[i].rect, L.cells[j].rect)).toBe(false);
  });

  it("keeps every cell inside the page", () => {
    for (const c of L.cells) {
      expect(c.rect.x).toBeGreaterThan(0);
      expect(c.rect.x + c.rect.w).toBeLessThan(L.width);
      expect(c.rect.y + c.rect.h).toBeLessThan(L.height);
    }
  });

  it("puts each view name over its own column", () => {
    L.columns.forEach((col, v) => {
      const cell = L.cells.find((c) => c.view === v)!.rect;
      expect(col.x).toBe(cell.x + cell.w / 2);
      expect(col.y).toBeLessThan(cell.y);
    });
  });

  it("puts the changes below the grid and grows the page for more lines", () => {
    const lowest = Math.max(...L.cells.map((c) => c.rect.y + c.rect.h));
    expect(L.notes.y).toBeGreaterThan(lowest);
    expect(sheetLayout(6, 10).height).toBeGreaterThan(L.height);
  });

  it("leaves room for one line when nothing changed", () => {
    expect(sheetLayout(6, 0).height).toBe(sheetLayout(6, 1).height);
  });

  it("puts the disclaimer below the notes and inside the page, however many notes", () => {
    for (const n of [0, 1, 10]) {
      const S = sheetLayout(6, n);
      expect(S.footer.y).toBeGreaterThan(S.notes.y + (Math.max(1, n) - 1) * 26);
      expect(S.footer.y).toBeLessThan(S.height);
      expect(S.footer.x).toBeGreaterThanOrEqual(0);
    }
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
