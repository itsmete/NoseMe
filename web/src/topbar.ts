// The top bar from MC's drafts (#139): the brand, the four steps with the current one marked, and "Verilerimi sil".
// Shared by every screen; each passes its step.
import { h } from "./dom";
import { t } from "./strings";
import { themeButton } from "./theme";

export const STEPS = ["photos", "model", "edit", "compare"] as const;
export type Step = (typeof STEPS)[number];

/** Each step's state for `current`: the ones before it are done. */
export function stepStates(current: Step): ("done" | "current" | "next")[] {
  const at = STEPS.indexOf(current);
  return STEPS.map((_, i) => (i < at ? "done" : i === at ? "current" : "next"));
}

/** `onDelete` null leaves out "Verilerimi sil"; `keepSlot` keeps its place empty instead, so the steps never shift
 * when compare hides it (#369 review). */
export function topbar(current: Step, onDelete: (() => void) | null, keepSlot = false): HTMLElement {
  const states = stepStates(current);
  return h("header", { class: "topbar" },
    h("span", { class: "brand" }, t.title),
    h("ol", { class: "steps" }, ...STEPS.map((s, i) =>
      h("li", { class: states[i] === "done" ? "done" : "", "aria-current": states[i] === "current" ? "step" : false },
        h("span", { class: "num" }, String(i + 1)), h("span", {}, t.steps[s])))),
    onDelete ? h("button", { type: "button", class: "link del", "data-key": "wipe", onclick: onDelete }, t.deleteAll)
      : keepSlot ? h("button", { type: "button", class: "link del", style: "visibility:hidden", "aria-hidden": "true", tabindex: "-1" }, t.deleteAll) : null,
    themeButton(t.theme)); // the sun / moon at the right end (design #399)
}

/** The step the top bar marks for an editor mode: Düzenle while editing, Karşılaştır in either compare mode (#367). */
export const editorStep = (mode: "single" | "side" | "curtain"): "edit" | "compare" => (mode === "single" ? "edit" : "compare");

/** The delete link per editor step: shown while editing; in compare its place stays but empty, so the steps hold still. */
export const deleteLink = (step: "edit" | "compare"): "shown" | "slot" => (step === "edit" ? "shown" : "slot");
