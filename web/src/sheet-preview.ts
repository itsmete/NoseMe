// The Pafta page (drafts/sheet.html, gap list #367): the A4 sheet scaled to the window under a toolbar, "Geri dön",
// "Görünümler çiziliyor" while the 12 views are drawn (buttons disabled), then "Yazdır" and "PDF olarak kaydet".
// Both open the browser's print dialog (it offers Save as PDF); print shows the page alone, A4 landscape, no margin.
// A layer over the app, so the editor and its state stay as they are underneath.
import "./sheet-view.css"; // its own file: also on the drafted screens, where style.css is off
import { h } from "./dom";
import { pinLight } from "./theme";
import { sheetOrError } from "./sheet";
import { t } from "./strings";

/** The toolbar's state: drawing (buttons off), ready, or the reason it could not be drawn. */
export function previewState(sheet: HTMLCanvasElement | string | null): { status: string; ready: boolean } {
  if (sheet === null) return { status: t.sheetPage.rendering, ready: false };
  return typeof sheet === "string" ? { status: sheet, ready: false } : { status: "", ready: true };
}

/** Opens the page; Geri dön or Esc closes it and gives the focus back. */
export function openSheetPreview(make: () => HTMLCanvasElement, returnTo: HTMLElement | null = document.activeElement as HTMLElement | null): void {
  const opener = returnTo;
  const status = h("span", { class: "status state small mid", "aria-live": "polite" });
  const print = h("button", { type: "button", class: "btn", onclick: () => window.print() }, t.sheetPage.print) as HTMLButtonElement;
  const pdf = h("button", { type: "button", class: "btn btn-primary", onclick: () => window.print() }, t.sheetPage.pdf) as HTMLButtonElement;
  const page = h("div", { class: "sheet-fit" });
  const app = document.getElementById("app"); // the editor behind stays out of Tab and screen readers (#407 review)
  const unpin = pinLight(); // the Pafta is paper: light in either theme (design #392)
  const close = () => { unpin(); layer.remove(); app?.removeAttribute("inert"); document.body.classList.remove("printing-sheet"); removeEventListener("keydown", onKey); opener?.focus(); };
  const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
  const back = h("button", { type: "button", class: "link", onclick: close }, t.sheetPage.back);
  const layer = h("div", { class: "sheet-view", role: "dialog", "aria-modal": "true", "aria-label": t.sheetTitle },
    h("div", { class: "bar" }, back, status, print, pdf), page);
  const show = (sheet: HTMLCanvasElement | string | null) => {
    const s = previewState(sheet);
    status.textContent = s.status;
    print.disabled = pdf.disabled = !s.ready;
    if (sheet instanceof HTMLCanvasElement) page.replaceChildren(h("img", { class: "sheet-page", src: sheet.toDataURL("image/png"), alt: t.sheetTitle }));
  };
  show(null);
  document.body.append(layer);
  app?.setAttribute("inert", "");
  document.body.classList.add("printing-sheet");
  addEventListener("keydown", onKey);
  back.focus();
  setTimeout(() => { if (layer.isConnected) show(sheetOrError(make)); }, 30); // the status shows before the views are drawn
}
