// One tool as a row of the tool panel (web/design/drafts/tool-panel.html, #139). Closed: the name and the value.
// Open: the slider with a mark at "no change" and the span from there filled, the two step buttons showing the step
// itself ("−0,5 mm" / "+0,5 mm", MC on the editor draft) with the tool's ends as their names, and "Sıfırla" once it changed. One slider shows at a time: the row
// under the pointer, else the chosen one (MC's notes in #186).
import { h } from "./dom";
import { snap } from "./editor-state";
import { formatValue } from "./panel";
import { t } from "./strings";
import type { Tool } from "./types";

/** How far one press of a step button moves, per unit (the draft's values). */
export const STEP_BUTTON: Record<Tool["unit"], number> = { mm: 0.5, deg: 1, percent: 10 };

/** The value one step button press gives: one step toward that end, on the slider's grid, never past the end. */
export const stepFrom = (tool: Tool, value: number, dir: 1 | -1) => snap(tool, value + dir * STEP_BUTTON[tool.unit]);

/** What a step button shows: the step itself, "−0,5 mm", "+1°" or "−%10"; its accessible name stays the end's word. */
export function stepLabel(tool: Tool, dir: 1 | -1): string {
  const s = STEP_BUTTON[tool.unit];
  if (tool.unit === "percent") return `${dir < 0 ? "−" : "+"}%${s}`;
  return formatValue({ ...tool, step: s }, dir * s);
}

const pct = (tool: Tool, v: number) => ((v - tool.min) / (tool.max - tool.min)) * 100;

/** Where the "no change" mark sits and which span is filled for `value`, in % of the track. */
export function trackFill(tool: Tool, value: number) {
  const a = pct(tool, Math.min(tool.default, value)), b = pct(tool, Math.max(tool.default, value));
  return { zero: pct(tool, tool.default), left: a, width: b - a };
}

/** The row whose slider shows: the one under the pointer, else the chosen one, else none. */
export const shownRow = (hover: string | null, open: string | null) => hover ?? open;

/** How long the pointer rests before the shown slider follows it (#186): 40 ms onto a row, 160 ms off the list. */
export const hoverDelay = (id: string | null) => (id ? 40 : 160);

/** Everything a row shows for value `v`, as data, so each state is testable without a DOM. */
export function rowState(tool: Tool, v: number, shown: boolean) {
  const changed = v !== tool.default;
  return { shown, changed, expanded: String(shown), minDisabled: v <= tool.min, maxDisabled: v >= tool.max, resetHidden: !changed };
}

export interface RowEvents {
  open(): void;
  /** The slider moves: preview. */
  input(value: number): void;
  /** The slider was let go: one undo step. */
  change(): void;
  /** A button set a value: preview and one undo step at once. */
  set(value: number): void;
  /** The pointer is over a step button ("neg" or "pos"), or left it (null): only that end's arrow stays ink. */
  end?(end: End | null): void;
}
export type End = "neg" | "pos";

export function toolRow(tool: Tool, on: RowEvents) {
  const id = `tool-${tool.id}`;
  const value = h("span", { class: "tool-value" });
  const head = h("button", { type: "button", class: "tool-head", "aria-expanded": "false", "aria-controls": `${id}-body`, onclick: on.open },
    h("span", { class: "tool-name" }, tool.label.tr), value);
  const fill = h("div", { class: "fill" });
  const zero = h("div", { class: "zero" });
  const real = h("div", { class: "real", hidden: true }); // the ideal band (design #394), under the fill
  const input = h("input", {
    id, type: "range", min: String(tool.min), max: String(tool.max), step: String(tool.step), "aria-label": tool.label.tr,
  }) as HTMLInputElement;
  input.addEventListener("input", () => on.input(input.valueAsNumber));
  input.addEventListener("change", on.change);
  let current = tool.default;
  const ends = t.toolEnds[tool.id] ?? { min: "−", max: "+" };
  const neg = h("button", { type: "button", class: "step", "aria-label": `${ends.min}, ${stepLabel(tool, -1)}`, title: ends.min,
    onclick: () => on.set(stepFrom(tool, current, -1)) }, stepLabel(tool, -1)) as HTMLButtonElement;
  const pos = h("button", { type: "button", class: "step", "aria-label": `${ends.max}, ${stepLabel(tool, 1)}`, title: ends.max,
    onclick: () => on.set(stepFrom(tool, current, 1)) }, stepLabel(tool, 1)) as HTMLButtonElement;
  const resetOne = h("button", { type: "button", class: "reset-one", onclick: () => on.set(tool.default) }, t.resetOne);
  // A disabled end (the value is at its limit) never takes the ink, also when a click just reached it (#383 review).
  for (const [b, e] of [[neg, "neg"], [pos, "pos"]] as const) {
    b.addEventListener("pointerenter", () => on.end?.(b.disabled ? null : e));
    b.addEventListener("pointerleave", () => on.end?.(null));
    b.addEventListener("click", () => { if (b.disabled) on.end?.(null); });
  }
  const el = h("div", { class: "tool", "data-id": tool.id }, head,
    h("div", { class: "tool-body", id: `${id}-body` }, h("div", { class: "in" },
      h("div", { class: "slider" }, h("div", { class: "track" }, real, fill, zero), input),
      h("div", { class: "steps" }, neg, resetOne, pos))));

  return {
    el,
    input,
    /** The ideal band in steps of `of` along the track, darker while the value is in it; none with null. */
    band(b: { from: number; to: number; on: boolean; best: number } | null, of: number, total: number) {
      real.hidden = !b;
      if (!b) return;
      real.classList.toggle("on", b.on);
      real.style.left = `calc(${(b.from / of) * 100}% - 4px)`;
      real.style.width = `calc(${((b.to - b.from) / of) * 100}% + 8px)`;
      real.title = t.idealBand(b.best, total);
    },
    /** Show `v` and whether this row's slider shows. */
    sync(v: number, shown: boolean) {
      current = v;
      const s = rowState(tool, v, shown);
      el.classList.toggle("shown", s.shown);
      el.classList.toggle("changed", s.changed);
      head.setAttribute("aria-expanded", s.expanded);
      value.textContent = formatValue(tool, v);
      if (input.valueAsNumber !== v) input.value = String(v);
      const f = trackFill(tool, v);
      zero.style.left = `${f.zero}%`;
      fill.style.left = `${f.left}%`;
      fill.style.width = `${f.width}%`;
      neg.disabled = s.minDisabled;
      pos.disabled = s.maxDisabled;
      resetOne.hidden = s.resetHidden;
    },
  };
}
