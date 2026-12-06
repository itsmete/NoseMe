// Slider values with undo and reset (F10, F11). Pure: every function returns a new state, no DOM.
// A drag is one step: `preview` follows the slider while it moves, `commit` records it when it is let go.
import type { Tool } from "./types";

export type Values = Record<string, number>;

export interface EditorState {
  values: Values; // what the model shows now
  committed: Values; // values at the last recorded step
  past: Values[]; // older steps, newest last
}

export const HISTORY = 100; // older steps are dropped, so a long session keeps memory flat

/**
 * Onto the slider's grid (min + k * step) inside [min, max], like a range input: a max that is off the grid
 * is never passed. Float noise is rounded away.
 */
export function snap(tool: Tool, value: number): number {
  const grid = (k: number) => Math.round((tool.min + k * tool.step) * 1e6) / 1e6;
  const clamped = Math.min(tool.max, Math.max(tool.min, value));
  let k = Math.round((clamped - tool.min) / tool.step);
  if (grid(k) > tool.max) k -= 1;
  return grid(k);
}

export function defaults(tools: Tool[]): Values {
  return Object.fromEntries(tools.map((t) => [t.id, snap(t, t.default)]));
}

export function initial(tools: Tool[]): EditorState {
  const values = defaults(tools);
  return { values, committed: values, past: [] };
}

/**
 * `initial`, but starting from saved values where they still apply (DK U: a reload forgot every tool). An id the
 * tools no longer have is dropped; one they do but the save does not keeps its default. History restarts, since
 * only the committed values were saved, not the steps to them.
 */
export function restored(tools: Tool[], saved: Values): EditorState {
  const values = defaults(tools);
  for (const tool of tools) if (Number.isFinite(saved[tool.id])) values[tool.id] = snap(tool, saved[tool.id]!);
  return { values, committed: values, past: [] };
}

const same = (a: Values, b: Values) => Object.keys(a).every((k) => a[k] === b[k]);

/** The slider moved. The model follows, history does not change yet. Unknown ids and NaN are ignored. */
export function preview(s: EditorState, tool: Tool | undefined, value: number): EditorState {
  if (!tool || !(tool.id in s.values) || Number.isNaN(value)) return s;
  const v = snap(tool, value);
  return v === s.values[tool.id] ? s : { ...s, values: { ...s.values, [tool.id]: v } };
}

/** The slider was let go: record one step, unless nothing changed since the last one. */
export function commit(s: EditorState): EditorState {
  if (same(s.values, s.committed)) return s;
  return { values: s.values, committed: s.values, past: [...s.past, s.committed].slice(-HISTORY) };
}

/** A change that is done at once (keyboard, a button): preview and commit together. */
export const setValue = (s: EditorState, tool: Tool | undefined, value: number) => commit(preview(s, tool, value));

/** Every tool back to its default. One step, so it can be undone. */
export function reset(s: EditorState, tools: Tool[]): EditorState {
  return commit({ ...s, values: defaults(tools) });
}

export const canUndo = (s: EditorState) => s.past.length > 0 || !same(s.values, s.committed);

/** Back one step. A drag that is not let go yet is dropped first. */
export function undo(s: EditorState): EditorState {
  if (!same(s.values, s.committed)) return { ...s, values: s.committed };
  if (s.past.length === 0) return s;
  const prev = s.past[s.past.length - 1];
  return { values: prev, committed: prev, past: s.past.slice(0, -1) };
}

export interface Change { id: string; value: number; unit: Tool["unit"] }

/** The changes list of changes.schema.json: tools away from their default, in tools.json order. */
export function changes(s: EditorState, tools: Tool[]): Change[] {
  return tools
    .filter((t) => s.values[t.id] !== snap(t, t.default))
    .map((t) => ({ id: t.id, value: s.values[t.id], unit: t.unit }));
}

/** The keys that matter for undo, so the decision can be tested without a DOM. */
export interface UndoKey { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }

const NOT_TEXT = new Set(["range", "button", "checkbox", "radio", "submit", "reset", "color", "file", "image"]);

/**
 * Ctrl+Z (Cmd+Z on a Mac) means undo, unless the focus is in a text field, which keeps its own undo. `field` is the
 * focused element's tag and input type, like "input:text" or "textarea"; a slider or a button is not a text field.
 * There is no redo, so Ctrl+Y and Ctrl+Shift+Z do nothing.
 */
export function isUndoKey(e: UndoKey, field: string): boolean {
  if (e.key.toLowerCase() !== "z" || e.ctrlKey === e.metaKey || e.altKey || e.shiftKey) return false;
  return !isTextField(field);
}

/** A field that takes typing (fieldOf in editor.ts names it): a text input, a text area, a select, an editable element. */
export function isTextField(field: string): boolean {
  return field === "textarea" || field === "select" || field === "editable" || (field.startsWith("input:") && !NOT_TEXT.has(field.slice(6)));
}
