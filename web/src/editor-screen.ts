// Editor screen (#18): loaded on demand from main.ts, so three.js is not in the first download.
import { api } from "./api";
import { h } from "./dom";
import { createEditor, type Editor } from "./editor";
import { loadEditor } from "./editor-load";
import { IC_EXPORT } from "./export";
import { openExport } from "./export-sheet";
import { IC_SHEET } from "./sheet";
import { t } from "./strings";
import { deleteLink, editorStep, topbar } from "./topbar";
import type { Job } from "./types";
import { loadHead } from "./viewer";

export interface EditorCtx {
  job: Job;
  wipe(): void;
  /** The processing screen is still up (#396): leave it until the editor can draw, so nothing blinks in between. */
  keep?: boolean;
  /** Stops the processing screen; called when this page replaces it. */
  release?: () => void;
}

/** Shows the editor for a done job. Returns a stop function that frees the 3D view. */
export function editorScreen(root: HTMLElement, ctx: EditorCtx): () => void {
  let stopped = false;
  let editor: Editor | null = null;
  const body = h("div", { class: "editor-wrap" });
  // The drafts' top bar (#367): Düzenle with "Verilerimi sil" while editing, Karşılaştır without it while comparing.
  let bar = topbar("edit", ctx.wipe);
  const setBar = (step: "edit" | "compare") => {
    const next = deleteLink(step) === "shown" ? topbar(step, ctx.wipe) : topbar(step, null, true);
    bar.replaceWith(next); bar = next;
  };
  let shown = false;
  const title = h("h1", { class: "sr-only" }, t.editorTitle); // names the step a screen reader is on: edit or compare
  const showPage = () => { if (!shown) { shown = true; ctx.release?.(); root.replaceChildren(bar, title, body); } };
  if (!ctx.keep) showPage();

  async function open() {
    if (shown) body.replaceChildren(h("p", { class: "notice", role: "status" }, t.opening)); // "Model açılıyor" until the first frame (README, #396)
    const r = await loadEditor(ctx.job, { json: api.jsonFile, head: loadHead });
    if (stopped) return; // the user left (or deleted the data) while it was loading
    showPage(); // the processing screen gives way only now
    if (r.kind === "error") {
      body.replaceChildren(h("p", { class: "status error", role: "alert" }, r.message), h("button", { onclick: open }, t.tryAgain));
      return;
    }
    try {
      editor = createEditor(r.head, r.tools, r.views, r.landmarks, ctx.job.id);
    } catch { // no WebGL (or it failed): a message and Tekrar dene, never a blank page (DK code check J)
      body.replaceChildren(h("p", { class: "status error", role: "alert" }, t.noWebgl), h("button", { onclick: open }, t.tryAgain));
      return;
    }
    editor.onMode((m) => { const step = editorStep(m); setBar(step); title.textContent = step === "compare" ? t.compare : t.editorTitle; });
    body.replaceChildren(editor.el);
    // The compare footer (drafts/compare.html): Pafta indir and Dışa aktar both open the export sheet (#367).
    const ed = editor, deps = { jobId: ctx.job.id, changes: ed.changes, lines: ed.lines, makeSheet: () => ed.makeSheet() };
    const btn = (svg: string, text: string, cls: string, toSheet: boolean) => {
      const b = h("button", { type: "button", class: cls, onclick: () => openExport(deps, toSheet) }, text);
      b.insertAdjacentHTML("afterbegin", svg); // fixed markup
      return b;
    };
    editor.addCompareBlock(h("footer", { class: "panel-foot compare-foot" },
      btn(IC_SHEET, t.sheetButton, "ghost", true), btn(IC_EXPORT, t.exportTitle, "primary", false)));
  }

  open();
  return () => { stopped = true; editor?.dispose(); };
}

/** The editor and compare as MC's approved drafts (src/draft/editor.ts), loaded with three.js on demand. */
export { editorPage } from "./draft/editor";
