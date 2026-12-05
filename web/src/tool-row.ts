// One tool as a row of the tool panel (web/design/drafts/tool-panel.html, #139). Closed: the name and the value.
// Open: the slider with a mark at "no change" and the span from there filled, the two step buttons named by the
// tool's ends ("Geri çek" / "Öne çıkar"), and "Sıfırla" once it changed. One row is open at a time.
import { h } from "./dom";
import { snap } from "./editor-state";
import { formatValue } from "./panel";
import { t } from "./strings";
import type { Tool } from "./types";

/** How far one press of a step button moves, per unit (the draft's values). */
export const STEP_BUTTON: Record<Tool["unit"], number> = { mm: 0.5, deg: 1, percent: 10 };

/** The value one step button press gives: one step toward that end, on the slider's grid, never past the end. */
export const stepFrom = (tool: Tool, value: number, dir: 1 | -1) => snap(tool, value + dir * STEP_BUTTON[tool.unit]);

const pct = (tool: Tool, v: number) => ((v - tool.min) / (tool.max - tool.min)) * 100;

/** Where the "no change" mark sits and which span is filled for `value`, in % of the track. */
export function trackFill(tool: Tool, value: number) {
  const a = pct(tool, Math.min(tool.default, value)), b = pct(tool, Math.max(tool.default, value));
  return { zero: pct(tool, tool.default), left: a, width: b - a };
}

export interface RowEvents {
  open(): void;
  /** The slider moves: preview. */
  input(value: number): void;
  /** The slider was let go: one undo step. */
  change(): void;
  /** A button set a value: preview and one undo step at once. */
  set(value: number): void;
}

export function toolRow(tool: Tool, on: RowEvents) {
  const id = `tool-${tool.id}`;
  const value = h("span", { class: "tool-value" });
  const head = h("button", { type: "button", class: "tool-head", "aria-expanded": "false", "aria-controls": `${id}-body`, onclick: on.open },
    h("span", { class: "tool-name" }, tool.label.tr), value);
  const fill = h("div", { class: "fill" });
  const zero = h("div", { class: "zero" });
  const input = h("input", {
    id, type: "range", min: String(tool.min), max: String(tool.max), step: String(tool.step), "aria-label": tool.label.tr,
  }) as HTMLInputElement;
  input.addEventListener("input", () => on.input(input.valueAsNumber));
  input.addEventListener("change", on.change);
  let current = tool.default;
  const ends = t.toolEnds[tool.id] ?? { min: "−", max: "+" };
  const neg = h("button", { type: "button", class: "step", onclick: () => on.set(stepFrom(tool, current, -1)) }, ends.min) as HTMLButtonElement;
  const pos = h("button", { type: "button", class: "step", onclick: () => on.set(stepFrom(tool, current, 1)) }, ends.max) as HTMLButtonElement;
  const resetOne = h("button", { type: "button", class: "reset-one", onclick: () => on.set(tool.default) }, t.resetOne);
  const el = h("div", { class: "tool", "data-id": tool.id }, head,
    h("div", { class: "tool-body", id: `${id}-body` },
      h("div", { class: "slider" }, h("div", { class: "track" }, fill, zero), input),
      h("div", { class: "steps" }, neg, resetOne, pos)));

  return {
    el,
    input,
    /** Show `v` and whether this row is the open one. */
    sync(v: number, open: boolean) {
      current = v;
      const changed = v !== tool.default;
      el.classList.toggle("open", open);
      el.classList.toggle("changed", changed);
      head.setAttribute("aria-expanded", String(open));
      value.textContent = formatValue(tool, v);
      if (input.valueAsNumber !== v) input.value = String(v);
      const f = trackFill(tool, v);
      zero.style.left = `${f.zero}%`;
      fill.style.left = `${f.left}%`;
      fill.style.width = `${f.width}%`;
      neg.disabled = v <= tool.min;
      pos.disabled = v >= tool.max;
      resetOne.hidden = !changed;
    },
  };
}
