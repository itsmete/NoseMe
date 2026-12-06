// The export sheet of the compare draft (drafts/compare.html openSheet, gap list #367): a modal sheet over a scrim.
// The model (GLB, or OBJ with its texture) with the changes list as a zip, and below it the Pafta part (PNG or PDF).
// It closes with Vazgeç, Esc or a click on the scrim, with the exit motion; focus goes back to the button that opened it.
import "./dialog-scrim.css"; // its own file: also on the drafted screens, where style.css is off
import { closeMs, onScrim } from "./confirm";
import { h } from "./dom";
import { downloadZip, type ExportFormat, IC_EXPORT } from "./export";
import type { Change } from "./editor-state";
import { IC_SHEET, type SheetChange, sheetPng } from "./sheet";
import { openSheetPreview } from "./sheet-preview";
import { t } from "./strings";

export interface ExportDeps {
  jobId: string;
  changes(): Change[];
  /** The changed tools as the sheet names them: "Burun sırtı kemeri", "−2,0 mm". */
  lines(): SheetChange[];
  makeSheet(): HTMLCanvasElement;
}

/** The "İçinde" list: the changes file with its count, then one line per changed tool, or the no-change line. */
export function contents(lines: SheetChange[]): [string, string][] {
  return [[t.exportSheet.changesFile, lines.length ? t.toolsChanged(lines.length) : ""],
    ...(lines.length ? lines.map((l): [string, string] => [l.name, l.value]) : [[t.exportSheet.changesNone, ""] as [string, string]])];
}

const withIcon = (svg: string, text: string, attrs: Record<string, string | ((e: Event) => void)>) => {
  const b = h("button", { type: "button", ...attrs }, text);
  b.insertAdjacentHTML("afterbegin", svg); // fixed markup
  return b;
};

/** Opens the sheet; `toSheet` puts the focus on "Pafta indir" instead of "İndir". */
export function openExport(d: ExportDeps, toSheet: boolean): void {
  const E = t.exportSheet, opener = document.activeElement as HTMLElement | null;
  let format: ExportFormat = "glb", sheetAs: "png" | "pdf" = "pdf";
  const status = h("p", { class: "status", role: "status" });
  const say = (kind: string, text: string) => { status.className = `status ${kind}`; status.textContent = text; };
  const choice = (f: ExportFormat, name: string, hint: string) => h("label", { class: "choice" },
    h("input", { type: "radio", name: "x-fmt", checked: f === format, onchange: () => { format = f; } }),
    h("span", {}, h("b", {}, name), h("span", {}, hint)));
  const dl = withIcon(IC_EXPORT, E.download, { class: "btn btn-primary" }) as HTMLButtonElement;
  dl.onclick = async () => { dl.disabled = true; await downloadZip(d.jobId, format, d.changes(), say); dl.disabled = false; };
  const tabs = h("div", { class: "tabs tabs-small", role: "group", "aria-label": E.sheetTitle });
  const tab = (k: "png" | "pdf", label: string) => {
    const b = h("button", { type: "button", "aria-pressed": String(k === sheetAs), onclick: () => {
      sheetAs = k;
      for (const x of tabs.children) x.setAttribute("aria-pressed", String(x === b));
    } }, label);
    return b;
  };
  tabs.append(tab("png", E.png), tab("pdf", E.pdf));
  const sheetBtn = withIcon(IC_SHEET, t.sheetButton, { class: "btn" });
  // PNG downloads at once; PDF opens the Pafta page (drafts/sheet.html, #367), where Yazdır and PDF olarak kaydet print it.
  sheetBtn.onclick = () => { say("", ""); if (sheetAs === "png") sheetPng(d.makeSheet, (m) => say("error", m)); else close(() => openSheetPreview(d.makeSheet, opener)); };
  const cancel = h("button", { type: "button", class: "btn btn-quiet" }, t.cancel);
  const dialog = h("dialog", { class: "scrim", "aria-labelledby": "x-title" },
    h("div", { class: "sheet export-sheet" },
      h("div", { class: "part" },
        h("h2", { class: "h2", id: "x-title" }, t.exportTitle),
        h("p", { class: "small muted" }, t.exportHint),
        h("div", { class: "choices" }, choice("glb", E.glb, E.glbHint), choice("obj", E.obj, E.objHint)),
        h("p", { class: "kicker" }, E.contains),
        h("ul", { class: "contents" }, ...contents(d.lines()).map(([a, b]) => h("li", {}, h("span", {}, a), h("span", {}, b)))),
        h("div", { class: "row-inline" }, dl, h("span", { class: "tiny muted" }, E.noCopy)),
        status),
      h("div", { class: "part" },
        h("h3", { class: "h3" }, E.sheetTitle),
        h("p", { class: "small muted" }, E.sheetHint),
        h("div", { class: "row-inline" }, tabs, sheetBtn)),
      h("div", { class: "sheet-foot" }, cancel))) as HTMLDialogElement;
  // `then` runs instead of the focus going back (the Pafta page opens once the sheet is gone).
  const close = (then?: () => void) => {
    if (dialog.classList.contains("out")) return;
    dialog.classList.add("out");
    setTimeout(() => { dialog.close(); dialog.remove(); if (then) then(); else opener?.focus(); }, closeMs(matchMedia("(prefers-reduced-motion: reduce)").matches));
  };
  cancel.addEventListener("click", () => close());
  dialog.addEventListener("click", (e) => { if (onScrim(e.target, dialog)) close(); });
  dialog.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  document.body.append(dialog);
  dialog.showModal();
  (toSheet ? sheetBtn : dl).focus();
}
