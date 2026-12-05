// Sheet (F17, web/design/drafts/sheet.html): one A4 landscape page. Case and date on top, the 6 standard views
// before (top row) and after (bottom row), every pair with the same camera, then the changes, the measures with
// their ideal band, and the disclaimer. PNG is this page rasterized; PDF is the same page through the print dialog.
import { h } from "./dom";
import { type BandSet, MEASURES, type Row } from "./measure";
import { formatMeasure, formatRange } from "./measure-panel";
import { formatValue } from "./panel";
import { t } from "./strings";
import type { Tool, View } from "./types";
import type { Viewer } from "./viewer";

/** One changed tool on the sheet: its name, the verb of its direction, the value in its unit. */
export interface SheetChange { name: string; verb: string; value: string }

/** The changes in tools.json order: "Burun sırtı kemeri", "Azalt", "−2,0 mm". */
export function sheetChanges(changes: { id: string; value: number }[], tools: Tool[]): SheetChange[] {
  return changes.flatMap((c) => {
    const tool = tools.find((x) => x.id === c.id);
    const verb = t.toolEnds[c.id]?.[c.value < 0 ? "min" : "max"] ?? "";
    return tool ? [{ name: tool.label.tr, verb, value: formatValue(tool, c.value) }] : [];
  });
}

// Everything in mm on the page, as in the draft. The cells keep the draft's 420:520.
export const PAGE = { w: 297, h: 210 };
export const CELL_ASPECT = 420 / 520;
const PAD = { top: 11, x: 12, bottom: 9 }, GAP = 5, CELL_GAP = 1.6, LABEL_COL = 9, VIEW_ROW = 4, ROW = 5, TITLE = 6, FOOT = 3.2;

/** Where everything goes, in mm, for `views` columns. `rowsFit`: measure table lines, header included. */
export function sheetLayout(views = 6) {
  const inner = PAGE.w - 2 * PAD.x;
  const w = (inner - LABEL_COL - views * CELL_GAP) / views, ch = w / CELL_ASPECT;
  const gridY = PAD.top + 8 + GAP, x0 = PAD.x + LABEL_COL + CELL_GAP;
  const rowY = [gridY + VIEW_ROW + CELL_GAP, gridY + VIEW_ROW + 2 * CELL_GAP + ch];
  const cells = (["before", "after"] as const).flatMap((side, r) => Array.from({ length: views }, (_, v) =>
    ({ view: v, side, rect: { x: x0 + v * (w + CELL_GAP), y: rowY[r], w, h: ch } })));
  const factsY = rowY[1] + ch + GAP, footY = PAGE.h - PAD.bottom, left = (inner - 9) / 2.55, space = footY - FOOT - GAP - factsY - TITLE;
  return {
    pad: PAD, cells,
    columns: Array.from({ length: views }, (_, v) => ({ x: x0 + v * (w + CELL_GAP) + w / 2, y: gridY + VIEW_ROW - 0.8 })),
    rows: rowY.map((y) => ({ x: PAD.x + LABEL_COL / 2, y: y + ch / 2 })),
    changes: { x: PAD.x, y: factsY, w: left, top: factsY + TITLE, bottom: factsY + TITLE + space },
    measures: { x: PAD.x + left + 9, y: factsY, w: inner - left - 9 },
    rowsFit: Math.floor(space / ROW),
    changeRow: (n: number) => Math.min(ROW, space / Math.max(n, 1)), // line height for n changes: 5 mm, less so all 12 tools fit
    footer: { y: footY },
  };
}

export interface SheetInfo { caseId: string; date: Date; changes: SheetChange[]; rows: Row[]; band: BandSet }

const SCALE = 10; // px per mm, about 254 dpi
const PX = 25.4 / 96; // one CSS px of the draft, in mm

/** Draws the page. `after` are the edited positions in mm. Colors and the font come from the tokens. */
export function drawSheet(viewer: Viewer, views: View[], base: Float64Array, after: Float64Array, info: SheetInfo): HTMLCanvasElement {
  const L = sheetLayout(views.length), m = (v: number) => v * SCALE;
  const canvas = document.createElement("canvas");
  canvas.width = m(PAGE.w);
  canvas.height = m(PAGE.h);
  const g = canvas.getContext("2d")!;
  const css = getComputedStyle(document.documentElement);
  const tok = (name: string) => css.getPropertyValue(name).trim() || "#121212";
  const font = css.getPropertyValue("--font").trim() || "system-ui, sans-serif";
  /** Text at (x, y) mm, its size in the draft's CSS px. Returns its width in mm. */
  const text = (s: string, x: number, y: number, size: number, color = "--ink", weight = 400, align: CanvasTextAlign = "left") => {
    g.font = `${weight} ${m(size * PX)}px ${font}`;
    g.fillStyle = tok(color);
    g.textAlign = align;
    g.fillText(s, m(x), m(y));
    return g.measureText(s).width / SCALE;
  };
  const hairline = (x: number, y: number, w: number) => { g.fillStyle = tok("--line"); g.fillRect(m(x), m(y), m(w), m(0.25)); };
  g.fillStyle = "#FFFFFF";
  g.fillRect(0, 0, canvas.width, canvas.height);

  // Header: brand and title on the left, case and date on the right
  const { pad } = L, top = pad.top + 6, right = PAGE.w - pad.x;
  text(t.sheetPageTitle, pad.x + text(t.title, pad.x, top, 15, "--ink", 600) + 6, top, 22, "--ink", 600);
  const pairs = [[t.sheetDate, info.date.toLocaleDateString("tr-TR", { day: "numeric", month: "long", year: "numeric" })]];
  if (info.caseId) pairs.unshift([t.sheetCase, info.caseId]);
  let x = right;
  for (const [label, value] of pairs.reverse()) {
    x -= text(value, x, top, 11, "--ink", 400, "right") + 1.5;
    x -= text(label, x, top, 11, "--muted", 400, "right") + 6;
  }

  // The grid: view names, row names written upwards, 12 cells
  views.forEach((v, i) => text(v.label.tr, L.columns[i].x, L.columns[i].y, 10, "--mid", 500, "center"));
  L.rows.forEach((r, i) => {
    g.save();
    g.translate(m(r.x), m(r.y));
    g.rotate(-Math.PI / 2);
    text(i ? t.after : t.before, 0, 1, 11, i ? "--ink" : "--mid", i ? 600 : 500, "center");
    g.restore();
  });
  for (const c of L.cells) { // a square render keeps the views.json framing across; the cell's tone fills above and below
    const r = c.rect, size = Math.round(m(r.w)), img = viewer.renderTo(views[c.view], c.side === "before" ? base : after, size, size);
    const [cr, cg, cb] = img.getContext("2d")!.getImageData(0, 0, 1, 1).data;
    g.save();
    g.beginPath();
    g.roundRect(m(r.x), m(r.y), m(r.w), m(r.h), m(3 * PX));
    g.fillStyle = `rgb(${cr} ${cg} ${cb})`;
    g.fill();
    g.clip();
    g.drawImage(img, m(r.x), m(r.y) + (m(r.h) - m(r.w)) / 2, m(r.w), m(r.w));
    g.restore();
  }

  // The changes and the measures (before, after, ideal, a check when inside, a triangle with a note)
  const title = (box: { x: number; y: number; w: number }, name: string, note: string) => {
    text(name, box.x, box.y + 3.4, 12, "--ink", 600);
    text(note, box.x + box.w, box.y + 3.4, 12, "--mid", 400, "right");
  };
  const C = L.changes;
  title(C, t.sheetChanges, String(info.changes.length));
  if (!info.changes.length) text(t.sheetNoChanges, C.x, C.top + 3.5, 10.5, "--mid");
  info.changes.forEach((c, i, all) => {
    const cr = L.changeRow(all.length), y = C.top + i * cr, lineY = y + 0.7 * cr; // the baseline as in a 5 mm line
    hairline(C.x, y, C.w);
    text(c.name, C.x, lineY, 10.5);
    text(c.verb, C.x + C.w * 0.58, lineY, 10.5, "--muted");
    text(c.value, C.x + C.w, lineY, 10.5, "--ink", 400, "right");
  });
  const M = L.measures, end = M.x + M.w - 6, col = [end - 48, end - 30, end];
  if (info.rows.length) {
    title(M, t.sheetMeasures, `${t.bands[info.band]} · ${t.inRange(info.rows.length, info.rows.filter((r) => r.inBand).length)}`);
    [t.before, t.after, t.sheetIdeal].forEach((s, i) => text(s, col[i], M.y + TITLE + 2.6, 9.5, "--muted", 500, "right"));
  }
  info.rows.slice(0, L.rowsFit - 1).forEach((r, i) => {
    const y = M.y + TITLE + 3.5 + i * ROW, unit = MEASURES.find((q) => q.id === r.id)!.unit;
    hairline(M.x, y, M.w);
    text(t.measures[r.id], M.x, y + 3.5, 10.5);
    text(formatMeasure(r.before, unit), col[0], y + 3.5, 10.5, "--muted", 400, "right");
    text(formatMeasure(r.after, unit), col[1], y + 3.5, 10.5, "--ink", 400, "right");
    text(formatRange(r.range, unit), col[2], y + 3.5, 10.5, "--muted", 400, "right");
    if (r.note || r.inBand) mark(r.note ? "M8 2.5l6 11H2z" : "M3 8.5l3 3 7-7", r.note ? "--accent-dark" : "--ink", M.x + M.w - 2, y + 2.5);
  });
  function mark(path: string, color: string, cx: number, cy: number) { // the draft's 16-unit icons at 10 px
    const s = (10 * PX) / 16;
    g.save();
    g.translate(m(cx - 8 * s), m(cy - 8 * s));
    g.scale(m(s), m(s));
    g.strokeStyle = tok(color);
    g.lineWidth = 2.2;
    g.lineCap = g.lineJoin = "round";
    g.stroke(new Path2D(path));
    g.restore();
  }

  // On every sheet: this file leaves the app
  text(t.sheetFooter, pad.x, L.footer.y, 9, "--muted");
  text(t.sheetCaveat, right, L.footer.y, 9, "--muted", 400, "right");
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
    const style = w.document.createElement("style"); // the page is one A4 landscape sheet, no margin
    style.textContent = "@page { size: A4 landscape; margin: 0; } html, body { margin: 0; } img { display: block; width: 297mm; height: 210mm; }";
    w.document.head.append(style);
    const img = w.document.createElement("img");
    img.src = url;
    img.onload = () => w.print();
    w.document.body.append(img);
  };
  const title = h("strong", { class: "with-ic" });
  title.innerHTML = IC_SHEET; // fixed markup
  title.append(t.sheetTitle);
  return h("div", { class: "tools" }, title,
    h("div", { class: "row" },
      h("button", { type: "button", class: "ghost", onclick: png }, t.sheetPng),
      h("button", { type: "button", class: "ghost", onclick: pdf }, t.sheetPdf)),
    status);
}

/** Pafta's icon (design #352): a page with the six views. Shared with the export panel's look. */
export const IC_SHEET = '<svg class="ic" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><rect x="2.5" y="3" width="13" height="12" rx="2"/><path d="M6.8 3v12M11.2 3v12M2.5 9h13"/></svg>';
