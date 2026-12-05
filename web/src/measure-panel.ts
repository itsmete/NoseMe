// The aesthetic analysis panel next to compare (F15, #110, web/design/compare-measures.md "Layout").
// One row per measure both heads can compute: before → after, a track with the ideal band, before as a ring,
// after as a dot. No single score. The band set is the user's pick; the app never guesses sex from a face.
import { h } from "./dom";
import { analyse, type BandSet, MEASURES, pointsAt, RAW, type LandmarksFile, type Row, summary, type Unit } from "./measure";
import { t } from "./strings";

/** A value for the panel: decimal comma, degrees and mm with one decimal, ratios with two. */
export function formatMeasure(v: number, unit: Unit, digits = unit === "ratio" ? 2 : 1): string {
  const n = Math.abs(v).toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false });
  return `${v < 0 ? "−" : ""}${n}${unit === "deg" ? "°" : unit === "mm" ? " mm" : ""}`;
}

/** "115–130°", "0,55–0,60", and "−6 ile −2 mm" when a dash would read as a minus. */
export function formatRange([lo, hi]: [number, number], unit: Unit): string {
  const d = unit === "ratio" ? 2 : Number.isInteger(lo) && Number.isInteger(hi) ? 0 : 1;
  const [a, b] = [formatMeasure(lo, "ratio", d), formatMeasure(hi, unit, d)];
  return lo < 0 ? `${a} ile ${b}` : `${a}–${b}`;
}

/** The summary line (#186): "3 / 8", then "ideal aralıkta", then "Öncesi 5" in a quieter tone. */
export function summaryParts(s: { total: number; after: number; before: number }) {
  return { big: `${s.after} / ${s.total}`, text: t.inRangeShort, before: t.beforeCount(s.before) };
}

/** Where a value sits on the row's track, 0 to 100. The track widens past the band to hold both values. */
export function trackPlace(range: [number, number], before: number, after: number) {
  const pad = (range[1] - range[0]) * 0.5;
  const lo = Math.min(range[0] - pad, before, after), hi = Math.max(range[1] + pad, before, after);
  const at = (v: number) => ((v - lo) / (hi - lo)) * 100;
  return { band: [at(range[0]), at(range[1])], before: at(before), after: at(after) };
}

const unitOf = (id: Row["id"]) => MEASURES.find((m) => m.id === id)!.unit;

function rowEl(r: Row, focused: boolean, focus: (id: Row["id"] | null) => void, current: () => Row["id"] | null): HTMLElement {
  const unit = unitOf(r.id);
  const p = trackPlace(r.range, r.before, r.after);
  const pin = (cls: string, x: number) => h("span", { class: cls, style: `left: ${x}%` });
  // Mouse: hover focuses the row's lines. Touch or pen: a tap toggles the focus, and it stays.
  return h("li", { class: focused ? "measure focused" : "measure", "data-id": r.id,
    onpointerenter: (e) => { if ((e as PointerEvent).pointerType === "mouse") focus(r.id); },
    onpointerup: (e) => { if ((e as PointerEvent).pointerType !== "mouse") focus(current() === r.id ? null : r.id); } },
    h("span", { class: "check", "aria-hidden": "true" }, r.inBand ? "✓" : ""),
    h("span", { class: "name" }, t.measures[r.id]),
    h("span", { class: "values" }, `${formatMeasure(r.before, unit)} → `, h("strong", {}, formatMeasure(r.after, unit))),
    h("div", { class: "track", "aria-hidden": "true" },
      h("span", { class: "band", style: `left: ${p.band[0]}%; width: ${p.band[1] - p.band[0]}%` }),
      pin("ring", p.before), pin("dot", p.after)),
    h("span", { class: "ideal" }, t.ideal(formatRange(r.range, unit))),
    r.note ? h("span", { class: "note" }, `▲ ${t.measureNotes[r.note]}`) : null);
}

/** The panel. `update` takes the unedited and the edited head (mm) and whether anything changed. */
export function measurePanel(landmarks: LandmarksFile, backToEdit: () => void, onFocus: (id: Row["id"] | null) => void = () => {}) {
  let focused: Row["id"] | null = null;
  const focus = (id: Row["id"] | null) => {
    if (id === focused) return;
    focused = id;
    for (const li of body.querySelectorAll<HTMLElement>(".measure[data-id]")) li.classList.toggle("focused", li.dataset.id === id);
    onFocus(id);
  };
  let set: BandSet = "general";
  let last: { base: ArrayLike<number>; after: ArrayLike<number>; changed: boolean } | null = null;
  const body = h("div", { class: "analysis-body" });
  const tabs = new Map<BandSet, HTMLElement>();
  const tabBar = h("div", { class: "tabs tabs-small", role: "group", "aria-label": t.band },
    ...(["general", "female", "male"] as const).map((s) => {
      const b = h("button", { type: "button", "aria-pressed": String(s === set), onclick: () => {
        set = s;
        for (const [k, el] of tabs) el.setAttribute("aria-pressed", String(k === set));
        draw();
      } }, t.bands[s]);
      tabs.set(s, b);
      return b;
    }));

  function draw() {
    if (!last) return;
    if (!last.changed) {
      body.replaceChildren(h("p", { class: "hint" }, t.noChange),
        h("button", { type: "button", class: "ghost", onclick: backToEdit }, t.backToEdit));
      return;
    }
    const before = pointsAt(landmarks, last.base), after = pointsAt(landmarks, last.after);
    const rows = analyse(before, after, set);
    const s = summaryParts(summary(rows));
    const raw = RAW.flatMap((m) => {
      const b = m.value(before), a = m.value(after);
      return b === null || a === null || !Number.isFinite(b) || !Number.isFinite(a) ? [] : [
        h("li", { class: "measure raw" }, h("span", { class: "name" }, t.rawMeasures[m.id]),
          h("span", { class: "values" }, `${formatMeasure(b, m.unit)} → `, h("strong", {}, formatMeasure(a, m.unit))))];
    });
    body.replaceChildren(
      h("p", { class: "summary" }, h("strong", { class: "big" }, s.big), h("span", {}, s.text), h("span", { class: "was" }, s.before)),
      tabBar,
      h("div", { class: "list" }, // scrolls under the pinned title, summary and band tabs (compare.html .list)
        h("ul", { class: "measures", onpointerleave: (e) => { if ((e as PointerEvent).pointerType === "mouse") focus(null); } },
          ...rows.map((r) => rowEl(r, r.id === focused, focus, () => focused))),
        ...(raw.length ? [h("h3", {}, t.rawTitle), h("ul", { class: "measures" }, ...raw)] : [])));
  }

  const el = h("section", { class: "analysis", "aria-label": t.analysisTitle },
    h("h2", {}, t.analysisTitle), body, h("p", { class: "hint" }, t.caveatShort));
  return { el, band: () => set, update(base: ArrayLike<number>, after: ArrayLike<number>, changed: boolean) { last = { base, after, changed }; draw(); } };
}
