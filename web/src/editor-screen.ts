// Editor screen (#18): loaded on demand from main.ts, so three.js is not in the first download.
import { api } from "./api";
import { h } from "./dom";
import { createEditor, type Editor } from "./editor";
import { loadEditor } from "./editor-load";
import { exportPanel } from "./export";
import { t } from "./strings";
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
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.editorTitle)),
    body,
    h("footer", { class: "bar" }, h("button", { class: "ghost danger", onclick: ctx.wipe }, t.deleteAll)),
  );

  async function open() {
    body.replaceChildren(h("p", { class: "notice", role: "status" }, t.loadingModel));
    const r = await loadEditor(ctx.job, { json: api.jsonFile, head: loadHead });
    if (stopped) return; // the user left (or deleted the data) while it was loading
    if (r.kind === "error") {
      body.replaceChildren(h("p", { class: "status error", role: "alert" }, r.message), h("button", { onclick: open }, t.tryAgain));
      return;
    }
    editor = createEditor(r.head, r.tools, r.views, r.landmarks, ctx.job.id.slice(0, 8));
    body.replaceChildren(editor.el);
    editor.el.querySelector(".panel")?.append(exportPanel(ctx.job.id, editor.changes)); // F12
  }

  open();
  return () => { stopped = true; editor?.dispose(); };
}
