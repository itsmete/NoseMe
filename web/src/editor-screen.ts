// Editor screen (#18): loaded on demand from main.ts, so three.js is not in the first download.
import { api } from "./api";
import { clock as fmt, h } from "./dom";
import { createEditor, type Editor } from "./editor";
import { loadEditor } from "./editor-load";
import { exportPanel } from "./export";
import { chipState, doneSentence, type stopwatch } from "./prefetch";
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
  // The clock chip (design #115): top left, running with "Model açılıyor" until the first frame, then a tick and
  // "Düzenlemeye hazır"; 4 s later it shrinks and stays. The time is the one since the first upload.
  const icon = h("span", { class: "icon", "aria-hidden": "true" }, "◐");
  const big = h("b", {});
  const label = h("span", {}, t.handoffOpening);
  const chip = h("p", { class: "clock-chip" }, icon, big, label); // not a live region: it ticks ten times a second
  const said = h("p", { class: "sr-only", "aria-live": "polite" }); // the done sentence, announced once
  const tick = () => { if (ctx.clock) big.textContent = fmt(ctx.clock.read()); };
  tick();
  const timer = setInterval(tick, 100);
  let shrink = 0;
  root.replaceChildren(
    h("header", {}, h("h1", {}, t.editorTitle)),
    h("div", { class: "handoff" }, chipState(ctx.clock) === "none" ? null : chip, said, body),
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
    if (chipState(ctx.clock) !== "none") editor.el.querySelector(".viewer")?.append(chip); // over the head, not the buttons
    editor.el.querySelector(".panel")?.append(exportPanel(ctx.job.id, editor.changes)); // F12
    // The first frame is drawn now; the clock stops once the browser has shown it. The timeout is a fallback for
    // a page that gets no animation frames (a hidden or throttled tab): the frame is already drawn by then.
    const stopClock = () => {
      clearInterval(timer);
      if (!ctx.clock?.running) return;
      const sentence = doneSentence(ctx.clock.stop());
      tick();
      chip.setAttribute("aria-label", sentence); // the done sentence: read out and shown on hover, not drawn
      chip.title = sentence;
      said.textContent = sentence;
      icon.textContent = "✓";
      label.textContent = t.handoffReady;
      chip.classList.add("ready");
      shrink = window.setTimeout(() => chip.classList.add("shrunk"), 4000);
    };
    requestAnimationFrame(stopClock);
    setTimeout(stopClock, 100);
  }

  open();
  return () => { stopped = true; clearInterval(timer); clearTimeout(shrink); editor?.dispose(); };
}
