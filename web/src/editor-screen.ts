// Editor screen (#18): loaded on demand from main.ts, so three.js is not in the first download.
import { api } from "./api";
import { clock as fmt, h } from "./dom";
import { createEditor, type Editor } from "./editor";
import { loadEditor } from "./editor-load";
import { exportPanel } from "./export";
import { doneSentence, type stopwatch } from "./prefetch";
import { t } from "./strings";
import type { Job } from "./types";
import { loadHead } from "./viewer";

export interface EditorCtx {
  job: Job;
  wipe(): void;
  /** F18: the time since the first upload; stopped at the head's first frame. None after a reload. */
  clock?: ReturnType<typeof stopwatch>;
}

/** Shows the editor for a done job. Returns a stop function that frees the 3D view. */
export function editorScreen(root: HTMLElement, ctx: EditorCtx): () => void {
  let stopped = false;
  let editor: Editor | null = null;
  const body = h("div", {});
  const big = h("span", {});
  const done = h("p", { class: "hint", role: "status" });
  const tick = () => { if (ctx.clock) big.textContent = fmt(ctx.clock.read()); };
  const time = h("div", {}, h("p", { class: "elapsed" }, `${t.clockUpload} `, big),
    h("p", { class: "hint" }, t.clockModel(fmt(ctx.job.elapsed_ms))), done);
  tick();
  const timer = setInterval(tick, 100);
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.editorTitle), ctx.clock ? time : null),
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
    editor = createEditor(r.head, r.tools, r.views);
    body.replaceChildren(editor.el);
    editor.el.querySelector(".panel")?.append(exportPanel(ctx.job.id, editor.changes)); // F12
    // The first frame is drawn now; the clock stops once the browser has shown it. The timeout is a fallback for
    // a page that gets no animation frames (a hidden or throttled tab): the frame is already drawn by then.
    const stopClock = () => {
      clearInterval(timer);
      if (!ctx.clock?.running) return;
      done.textContent = doneSentence(ctx.clock.stop());
      tick();
    };
    requestAnimationFrame(stopClock);
    setTimeout(stopClock, 100);
  }

  open();
  return () => { stopped = true; clearInterval(timer); editor?.dispose(); };
}
