// Editor body (F5, F6, F10, F11): the viewer and one slider per tool, with undo and reset.
// The sliders change the model live; a drag is one undo step (editor-state.ts).
import { h } from "./dom";
import { canUndo, commit, type EditorState, initial, preview, reset, undo } from "./editor-state";
import { formatValue, splitLevels, toolsCheck } from "./panel";
import { t } from "./strings";
import { applyTools } from "./tools";
import type { Tool, ToolsFile, ViewsFile } from "./types";
import { createViewer, type Head } from "./viewer";

export interface Editor {
  el: HTMLElement;
  state(): EditorState;
  dispose(): void;
}

export function createEditor(head: Head, toolsFile: ToolsFile, views: ViewsFile): Editor {
  const viewer = createViewer(head, views.fov_deg);
  viewer.setView(views.views.find((v) => v.id === "front") ?? views.views[0]);
  const check = toolsCheck(head.base.length / 3, toolsFile);
  const tools = check === "ok" ? toolsFile.tools : [];
  let state = initial(tools);
  const out = new Float64Array(head.base.length);
  const inputs = new Map<string, { input: HTMLInputElement; value: HTMLElement }>();

  // Slider events come faster than the screen; apply the tools at most once per frame.
  let frame = 0;
  const apply = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      viewer.setPositions(applyTools(head.base, tools, state.values, out));
    });
  };

  const undoBtn = h("button", { type: "button", onclick: () => set(undo(state)) }, t.undo) as HTMLButtonElement;
  const resetBtn = h("button", { type: "button", class: "ghost", onclick: () => set(reset(state, tools)) }, t.reset);

  /** Show a new state: sliders, numbers, the undo button and the model. */
  function set(next: EditorState) {
    if (next === state) return;
    state = next;
    for (const tool of tools) {
      const row = inputs.get(tool.id)!;
      row.input.value = String(state.values[tool.id]);
      row.value.textContent = formatValue(tool, state.values[tool.id]);
    }
    undoBtn.disabled = !canUndo(state);
    apply();
  }

  function slider(tool: Tool): HTMLElement {
    const id = `tool-${tool.id}`;
    const value = h("output", { for: id, class: "value" }, formatValue(tool, state.values[tool.id]));
    const input = h("input", {
      id, type: "range", min: String(tool.min), max: String(tool.max), step: String(tool.step),
      value: String(state.values[tool.id]),
      oninput: () => set(preview(state, tool, input.valueAsNumber)),
      onchange: () => set(commit(state)),
    }) as HTMLInputElement;
    inputs.set(tool.id, { input, value });
    return h("div", { class: "tool" }, h("label", { for: id }, tool.label.tr), value, input);
  }

  const { core, extra } = splitLevels(tools);
  const body = check === "ok"
    ? [
      h("div", { class: "tools" }, ...core.map(slider)),
      extra.length ? h("details", { class: "tools" }, h("summary", {}, t.moreTools), ...extra.map(slider)) : null,
      h("div", { class: "row" }, undoBtn, resetBtn),
    ]
    : [h("p", { class: "status warning", role: "status" }, check === "empty" ? t.toolsEmpty : t.toolsMismatch)];
  undoBtn.disabled = true;

  const el = h("section", { class: "editor" }, viewer.el, h("div", { class: "panel" }, ...body));
  return {
    el,
    state: () => state,
    dispose() { cancelAnimationFrame(frame); viewer.dispose(); el.remove(); },
  };
}
