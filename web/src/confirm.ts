// "Verilerimi sil" always opens the same confirm sheet (web/design/drafts/states.html?s=confirm, design README):
// a modal dialog over a scrim, focus on "Vazgeç", Esc and the scrim cancel, focus goes back to the link after.
import { h } from "./dom";
import { t } from "./strings";

/** How the sheet was closed. */
export type SheetClose = "do" | "cancel" | "escape" | "scrim";

/** Only "Sil" deletes; every other way out keeps the data. */
export const confirmed = (how: SheetClose) => how === "do";

/** A click on the scrim, not on the sheet inside it, cancels. */
export const onScrim = (target: EventTarget | null, scrim: EventTarget) => target === scrim;

/** The exit motion (design #319, style.css `.scrim.out`): 180 ms, none under reduced motion. */
export const closeMs = (reduced: boolean) => (reduced ? 0 : 180);

/** Opens the sheet; resolves true for "Sil". Focus returns to the element that opened it. */
export function confirmDelete(): Promise<boolean> {
  const opener = document.activeElement as HTMLElement | null;
  const cancel = h("button", { type: "button", class: "btn btn-quiet" }, t.cancel);
  const del = h("button", { type: "button", class: "btn btn-primary" }, t.deleteDo);
  const dialog = h("dialog", { class: "scrim", "aria-labelledby": "delete-title", "aria-describedby": "delete-text" },
    h("div", { class: "sheet" },
      h("h2", { class: "h2", id: "delete-title" }, t.deleteAll),
      h("p", { class: "body", id: "delete-text" }, t.deleteConfirm),
      h("ul", {}, ...[t.steps.photos, t.steps.model, t.sheetChanges].map((x) => h("li", {}, x))),
      h("div", { class: "sheet-foot" }, cancel, del))) as HTMLDialogElement;
  return new Promise((resolve) => {
    const close = (how: SheetClose) => {
      if (dialog.classList.contains("out")) return; // already closing
      dialog.classList.add("out"); // sinks and fades, then goes
      setTimeout(() => {
        dialog.close();
        dialog.remove();
        opener?.focus();
        resolve(confirmed(how));
      }, closeMs(matchMedia("(prefers-reduced-motion: reduce)").matches));
    };
    cancel.addEventListener("click", () => close("cancel"));
    del.addEventListener("click", () => close("do"));
    dialog.addEventListener("click", (e) => { if (onScrim(e.target, dialog)) close("scrim"); });
    dialog.addEventListener("cancel", (e) => { e.preventDefault(); close("escape"); });
    document.body.append(dialog);
    dialog.showModal();
    cancel.focus(); // the safe default
  });
}
