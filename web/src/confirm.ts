// "Verilerimi sil" always opens the same confirm sheet (web/design/drafts/states.html?s=confirm, design README):
// a modal dialog over a scrim, focus on "Vazgeç", Esc and the scrim cancel, focus goes back to the link after.
import "./dialog-scrim.css"; // its own file: also on the drafted screens, where style.css is off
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

/** Opens the delete sheet; resolves true for "Sil". Focus returns to the element that opened it. */
export function confirmDelete(): Promise<boolean> {
  return confirmSheet({ title: t.deleteAll, text: t.deleteConfirm, items: [t.steps.photos, t.steps.model, t.sheetChanges], doLabel: t.deleteDo });
}

/** "Baştan başla" (MC, 6 Dec): the same sheet; resolves true for "Baştan başla". */
export function confirmRestart(): Promise<boolean> {
  return confirmSheet({ title: t.restart.title, text: t.restart.text, doLabel: t.restart.do });
}

interface SheetText { title: string; text: string; items?: string[]; doLabel: string }

function confirmSheet(s: SheetText): Promise<boolean> {
  const opener = document.activeElement as HTMLElement | null;
  const cancel = h("button", { type: "button", class: "btn btn-quiet" }, t.cancel);
  const del = h("button", { type: "button", class: "btn btn-primary" }, s.doLabel);
  const dialog = h("dialog", { class: "scrim", "aria-labelledby": "sheet-title", "aria-describedby": "sheet-text" },
    h("div", { class: "sheet" },
      h("h2", { class: "h2", id: "sheet-title" }, s.title),
      h("p", { class: "body", id: "sheet-text" }, s.text),
      s.items ? h("ul", {}, ...s.items.map((x) => h("li", {}, x))) : null,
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
