// Sheet (F17): the 6 standard views before and after on one page, as a PNG, or as a PDF through the print dialog.
// Columns are the views, the top row is before and the bottom row after. Every pair uses the same camera.
import { h } from "./dom";
import { formatValue } from "./panel";
import { t } from "./strings";
import type { Tool, View } from "./types";
import type { Viewer } from "./viewer";

export interface Rect { x: number; y: number; w: number; h: number }
export interface SheetLayout {
  width: number;
  height: number;
  title: { x: number; y: number };
  rows: { label: string; y: number }[]; // row labels, left of the cells
  cells: { view: number; side: "before" | "after"; rect: Rect }[];
  columns: { x: number; y: number }[]; // view names, centered over each column
  notes: { x: number; y: number }; // first line of the changes list
  footer: { x: number; y: number }; // the disclaimer, last line of the page
}

/** The changes in words, one line per tool, in tools.json order: "Burun sırtı kemeri: −2,0 mm". */
export function sheetNotes(changes: { id: string; value: number }[], tools: Tool[]): string[] {
  return changes.flatMap((c) => {
    const tool = tools.find((x) => x.id === c.id);
    return tool ? [`${tool.label.tr}: ${formatValue(tool, c.value)}`] : [];
  });
}

export const CELL = 340;
const GAP = 12;
const MARGIN = 40;
const LABEL_W = 110;
const HEAD = 90;
const LINE = 26;

/** Where everything goes on the sheet for `views` columns and `notes` lines of changes. */
export function sheetLayout(views: number, notes: number): SheetLayout {
  const gridX = MARGIN + LABEL_W;
  const gridY = MARGIN + HEAD;
  const width = gridX + views * CELL + (views - 1) * GAP + MARGIN;
  const notesY = gridY + 2 * CELL + GAP + 40;
  const footerY = notesY + Math.max(1, notes) * LINE + 20;
  const height = footerY + MARGIN;
  const cells: SheetLayout["cells"] = [];
  (["before", "after"] as const).forEach((side, row) => {
    for (let v = 0; v < views; v++) {
      cells.push({ view: v, side, rect: { x: gridX + v * (CELL + GAP), y: gridY + row * (CELL + GAP), w: CELL, h: CELL } });
    }
  });
  return {
    width, height, cells,
    title: { x: MARGIN, y: MARGIN + 28 },
    rows: [{ label: t.sheetBefore, y: gridY + CELL / 2 }, { label: t.sheetAfter, y: gridY + CELL + GAP + CELL / 2 }],
    columns: Array.from({ length: views }, (_, v) => ({ x: gridX + v * (CELL + GAP) + CELL / 2, y: gridY - 14 })),
    notes: { x: MARGIN, y: notesY },
    footer: { x: MARGIN, y: footerY },
  };
}

/** Draws the sheet. `after` are the edited positions in mm; `notes` the changes in words (empty: none). */
export function drawSheet(viewer: Viewer, views: View[], base: Float64Array, after: Float64Array, notes: string[], date: Date): HTMLCanvasElement {
  const L = sheetLayout(views.length, notes.length);
  const canvas = document.createElement("canvas");
  canvas.width = L.width;
  canvas.height = L.height;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, L.width, L.height);
  for (const c of L.cells) {
    const img = viewer.renderTo(views[c.view], c.side === "before" ? base : after, c.rect.w, c.rect.h);
    g.drawImage(img, c.rect.x, c.rect.y);
  }
  g.fillStyle = "#191919";
  g.font = "600 28px system-ui, sans-serif";
  g.fillText(`${t.sheetTitle} · ${date.toLocaleString("tr-TR")}`, L.title.x, L.title.y);
  g.font = "600 22px system-ui, sans-serif";
  for (const r of L.rows) g.fillText(r.label, L.title.x, r.y);
  g.textAlign = "center";
  views.forEach((v, i) => g.fillText(v.label.tr, L.columns[i].x, L.columns[i].y));
  g.textAlign = "left";
  g.font = "20px system-ui, sans-serif";
  (notes.length ? notes : [t.sheetNoChanges]).forEach((line, i) => g.fillText(line, L.notes.x, L.notes.y + i * LINE));
  g.fillStyle = "#5d6673";
  g.font = "16px system-ui, sans-serif";
  g.fillText(t.sheetFooter, L.footer.x, L.footer.y); // on every sheet: this file leaves the app
  return canvas;
}

/** The sheet, or the message to show when drawing it failed (a lost WebGL context, a failed render). */
export function sheetOrError(make: () => HTMLCanvasElement): HTMLCanvasElement | string {
  try {
    return make();
  } catch {
    return t.unexpectedError;
  }
}

/** The sheet buttons: PNG download, and a print window for PDF. */
export function sheetPanel(make: () => HTMLCanvasElement): HTMLElement {
  const status = h("p", { class: "status", role: "status" });
  const sheet = () => {
    status.textContent = "";
    const r = sheetOrError(make);
    if (typeof r === "string") { status.textContent = r; return null; }
    return r;
  };
  const png = () => {
    sheet()?.toBlob((blob) => {
      if (!blob) { status.textContent = t.unexpectedError; return; }
      const a = h("a", { href: URL.createObjectURL(blob), download: "noseme-pafta.png" }) as HTMLAnchorElement;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
    }, "image/png");
  };
  const pdf = () => {
    const canvas = sheet();
    if (!canvas) return;
    const url = canvas.toDataURL("image/png");
    const w = window.open("", "_blank");
    if (!w) { status.textContent = t.sheetPopupBlocked; return; }
    w.document.title = t.sheetTitle;
    const img = w.document.createElement("img");
    img.src = url;
    img.style.width = "100%";
    img.onload = () => w.print();
    w.document.body.style.margin = "0";
    w.document.body.append(img);
  };
  return h("div", { class: "tools" }, h("strong", {}, t.sheetTitle),
    h("div", { class: "row" },
      h("button", { type: "button", class: "ghost", onclick: png }, t.sheetPng),
      h("button", { type: "button", class: "ghost", onclick: pdf }, t.sheetPdf)),
    status);
}
