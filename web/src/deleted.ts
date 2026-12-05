// After "Verilerimi sil" (design answer on #723, bus #731 c; web/design/drafts/states.html?s=deleted): a check mark,
// "Verileriniz silindi", one line on what went, and one button to home. Never straight to upload, on any device;
// on a phone, home's "Başla" then opens the capture guide again.
import { h } from "./dom";
import { t } from "./strings";

// Status is a shape (the drafts): done is a check in a ring.
const CHECK = '<svg viewBox="0 0 56 56" aria-hidden="true"><circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/>'
  + '<path d="M18 29l7 7 13-14" fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** Draws the deleted state into `root`; `home` opens the landing page. Returns a cleanup (nothing runs here). */
export function deletedScreen(root: HTMLElement, home: () => void): () => void {
  const mark = h("div", { class: "mark" });
  mark.innerHTML = CHECK; // fixed markup from this file
  const go = h("button", { type: "button", class: "btn btn-primary", onclick: home }, t.deletedState.action);
  root.replaceChildren(
    h("header", { class: "topbar" }, h("span", { class: "brand" }, t.title)),
    h("div", { class: "state-screen", role: "status" }, mark,
      h("h1", { class: "h1" }, t.deletedState.title),
      h("p", { class: "lead" }, t.deletedState.text),
      h("div", { class: "acts" }, go)));
  go.focus();
  return () => {};
}
