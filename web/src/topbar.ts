// The top bar from MC's drafts (#139): the brand, the four steps with the current one marked, and "Verilerimi sil".
// Shared by every screen; each passes its step.
import { h } from "./dom";
import { t } from "./strings";

export const STEPS = ["photos", "model", "edit", "compare"] as const;
export type Step = (typeof STEPS)[number];

/** Each step's state for `current`: the ones before it are done. */
export function stepStates(current: Step): ("done" | "current" | "next")[] {
  const at = STEPS.indexOf(current);
  return STEPS.map((_, i) => (i < at ? "done" : i === at ? "current" : "next"));
}

export function topbar(current: Step, onDelete: () => void): HTMLElement {
  const states = stepStates(current);
  return h("header", { class: "topbar" },
    h("span", { class: "brand" }, t.title),
    h("ol", { class: "steps" }, ...STEPS.map((s, i) =>
      h("li", { class: states[i] === "done" ? "done" : "", "aria-current": states[i] === "current" ? "step" : false },
        h("span", { class: "num" }, String(i + 1)), h("span", {}, t.steps[s])))),
    h("button", { type: "button", class: "link", onclick: onDelete }, t.deleteAll));
}
