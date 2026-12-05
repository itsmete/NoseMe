// Editor screen (#18): loaded on demand from main.ts, so three.js is not in the first download.
import { api } from "./api";
import { h } from "./dom";
import { createEditor, type Editor } from "./editor";
import { loadEditor } from "./editor-load";
import { exportPanel } from "./export";
import { t } from "./strings";
import { deleteLink, editorStep, topbar } from "./topbar";
import type { Job } from "./types";
import { loadHead } from "./viewer";

export interface EditorCtx {
  job: Job;
  wipe(): void;
}

/** Shows the editor for a done job. Returns a stop function that frees the 3D view. */
export function editorScreen(root: HTMLElement, ctx: EditorCtx): () => void {
  let stopped = false;
  let editor: Editor | null = null;
  const body = h("div", {});
  // The drafts' top bar (#367): Düzenle with "Verilerimi sil" while editing, Karşılaştır without it while comparing.
  let bar = topbar("edit", ctx.wipe);
  const setBar = (step: "edit" | "compare") => {
    const next = deleteLink(step) === "shown" ? topbar(step, ctx.wipe) : topbar(step, null, true);
    bar.replaceWith(next); bar = next;
  };
  root.replaceChildren(bar, h("h1", { class: "sr-only" }, t.editorTitle), body);

  async function open() {
    body.replaceChildren(h("p", { class: "notice", role: "status" }, t.loadingModel));
    const r = await loadEditor(ctx.job, { json: api.jsonFile, head: loadHead });
    if (stopped) return; // the user left (or deleted the data) while it was loading
    if (r.kind === "error") {
      body.replaceChildren(h("p", { class: "status error", role: "alert" }, r.message), h("button", { onclick: open }, t.tryAgain));
      return;
    }
    editor = createEditor(r.head, r.tools, r.views, r.landmarks, ctx.job.id.slice(0, 8));
    editor.onMode((m) => setBar(editorStep(m)));
    body.replaceChildren(editor.el);
    editor.addCompareBlock(exportPanel(ctx.job.id, editor.changes)); // F12, while comparing (#367)
  }

  open();
  return () => { stopped = true; editor?.dispose(); };
}
