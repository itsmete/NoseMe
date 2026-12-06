// The top bar from MC's drafts (#139): the brand, the four steps with the current one marked, and "Verilerimi sil".
// Shared by every screen; each passes its step.
import { h } from "./dom";
import { go, PATHS } from "./router";
import { t } from "./strings";
import { themeButton } from "./theme";

export const STEPS = ["photos", "model", "edit", "compare"] as const;
export type Step = (typeof STEPS)[number];

/** The NoseMe mark (MC, 6 Dec, design #464): a nose in profile looking left, outer line only, with the İyileştir
 * sparkle on its right. `currentColor` so it follows the brand text in either theme. */
const MARK = '<svg viewBox="0 0 32 32" aria-hidden="true"><path transform="translate(-4 0)" d="M21.6 1.6C21 3.4 20.6 5.4 19.9 7.4C18.6 11 15.4 14.2 12 17.2C9.4 19.4 8.4 22.6 10.8 23C12.4 23.3 13.8 24 15.2 23.4C16.4 22.9 17.6 23.6 18.4 26.2" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/><path d="M23.5 16c.56 3.67 2.33 5.44 6 6-3.67.56-5.44 2.33-6 6-.56-3.67-2.33-5.44-6-6 3.67-.56 5.44-2.33 6-6z" fill="currentColor"/></svg>';

/** The brand: the mark, then "NoseMe". One helper so the top bar, the home page and the state screens never differ (design #464). */
export function brand(): HTMLElement {
  const mark = h("span", { class: "mark", "aria-hidden": "true" });
  mark.innerHTML = MARK; // fixed markup from this file
  return h("span", { class: "brand" }, mark, t.title);
}

// "Baştan başla" (MC, 6 Dec): main.ts sets what it does; every top bar with "Verilerimi sil" shows it before that link.
let restart: (() => void) | null = null;
export const setRestart = (fn: () => void) => { restart = fn; };

/** The steps that link back from `current` (MC, 6 Dec): the photos, once the model is there (editing or comparing).
 * The model step has no screen to go back to, and while it forms the photos cannot change. */
export const backLinks = (current: Step): Step[] => (current === "edit" || current === "compare" ? ["photos"] : []);

/** Each step's state for `current`: the ones before it are done. */
export function stepStates(current: Step): ("done" | "current" | "next")[] {
  const at = STEPS.indexOf(current);
  return STEPS.map((_, i) => (i < at ? "done" : i === at ? "current" : "next"));
}

/** `onDelete` null leaves out "Verilerimi sil"; `keepSlot` keeps its place empty instead, so the steps never shift
 * when compare hides it (#369 review). */
export function topbar(current: Step, onDelete: (() => void) | null, keepSlot = false): HTMLElement {
  const states = stepStates(current), back = backLinks(current);
  const item = (s: Step, i: number) => [h("span", { class: "num" }, String(i + 1)), h("span", { class: "step-name" }, t.steps[s])];
  return h("header", { class: "topbar" },
    brand(),
    h("ol", { class: "steps" }, ...STEPS.map((s, i) => back.includes(s)
      // A passed step is a link back to its screen; on narrow screens it stays as its number (`prev`).
      ? h("li", { class: "done back prev" }, h("a", { href: PATHS.upload, onclick: (e: Event) => { e.preventDefault(); go("upload"); } }, ...item(s, i)))
      : h("li", { class: states[i] === "done" ? "done" : "", "aria-current": states[i] === "current" ? "step" : false }, ...item(s, i)))),
    onDelete && restart ? h("button", { type: "button", class: "link restart", "data-key": "restart", onclick: restart }, t.restart.label) : null,
    onDelete ? h("button", { type: "button", class: "link del", "data-key": "wipe", onclick: onDelete }, t.deleteAll)
      : keepSlot ? h("button", { type: "button", class: "link del", style: "visibility:hidden", "aria-hidden": "true", tabindex: "-1" }, t.deleteAll) : null,
    themeButton(t.theme)); // the sun / moon at the right end (design #399)
}

/** The step the top bar marks for an editor mode: Düzenle while editing, Karşılaştır in either compare mode (#367). */
export const editorStep = (mode: "single" | "side" | "curtain"): "edit" | "compare" => (mode === "single" ? "edit" : "compare");

/** The delete link per editor step: shown while editing; in compare its place stays but empty, so the steps hold still. */
export const deleteLink = (step: "edit" | "compare"): "shown" | "slot" => (step === "edit" ? "shown" : "slot");
