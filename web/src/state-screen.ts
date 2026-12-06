// Full-screen states (web/design/drafts/states.html, design README "States"): a status shape, a title, one line, a
// pulse while the app waits by itself, and one or two buttons. For the moments with nothing else to show: no
// connection, a capture that is gone, a model that does not open, a full queue, and after "Verilerimi sil".
import { h } from "./dom";
import { t } from "./strings";
import { themeButton } from "./theme";
import { brand } from "./topbar";

// Status is a shape: ring = nothing there, half disc = waiting, triangle = needs attention, check = done,
// diamond = failed (always in --accent-dark).
const SHAPE = {
  ring: '<circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/>',
  half: '<circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/><path d="M28 6a22 22 0 0 1 0 44z" fill="currentColor"/>',
  triangle: '<path d="M28 7l23 41H5z" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round"/>',
  check: '<circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/>'
    + '<path d="M18 29l7 7 13-14" fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>',
  diamond: '<path d="M28 5l23 23-23 23L5 28z" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round"/>',
};

export type StateId = "notFound" | "queueFull" | "offline" | "loadFailed" | "deleted";
/** Each state's shape; the draft offers "Verilerimi sil" only where something may still be stored. */
export const STATE_LOOK: Record<StateId, { shape: keyof typeof SHAPE; failed?: boolean; canDelete: boolean }> = {
  notFound: { shape: "ring", canDelete: false },
  queueFull: { shape: "half", canDelete: true },
  offline: { shape: "triangle", canDelete: true },
  loadFailed: { shape: "diamond", failed: true, canDelete: true },
  deleted: { shape: "check", canDelete: false },
};

export interface StateAction { label: string; run: () => void; primary?: boolean }
export interface StateOptions {
  /** Replaces the state's line, for example with the API's own message. */
  text?: string;
  /** Buttons, the secondary one first; the primary one gets the focus. Default: the state's action as primary. */
  actions: StateAction[];
  /** The top bar's "Verilerimi sil", shown only where the state allows it. */
  onDelete?: () => void;
}

/** Draws state `id` into `root`, top bar included. Returns the primary button (already focused). */
export function stateScreen(root: HTMLElement, id: StateId, o: StateOptions): HTMLButtonElement | null {
  const look = STATE_LOOK[id], words = t.states[id];
  const mark = h("div", { class: look.failed ? "mark failed" : "mark", "aria-hidden": "true" });
  mark.innerHTML = `<svg viewBox="0 0 56 56">${SHAPE[look.shape]}</svg>`; // fixed markup from this file
  const waiting = "waiting" in words && words.waiting
    ? h("div", { class: "wait" }, h("span", { class: "pulse" }), h("span", {}, words.waiting)) : null;
  const buttons = o.actions.map((a) => h("button", { type: "button", class: a.primary ? "btn btn-primary" : "btn", onclick: a.run }, a.label));
  const del = look.canDelete && o.onDelete ? h("button", { type: "button", class: "link del", onclick: o.onDelete }, t.deleteAll) : null;
  root.replaceChildren(
    h("header", { class: "topbar" }, brand(), h("span", { class: "grow" }), del, themeButton(t.theme)),
    h("div", { class: "state-screen", role: id === "deleted" ? "status" : "alert" }, mark,
      h("h1", { class: "h1" }, words.title),
      h("p", { class: "lead" }, o.text ?? words.text),
      waiting,
      h("div", { class: "acts" }, ...buttons)));
  const primary = (buttons.find((b) => b.classList.contains("btn-primary")) ?? null) as HTMLButtonElement | null;
  primary?.focus();
  return primary;
}

/**
 * Waits by itself, without a countdown (DECISIONS rows 18 and 22): every `everyMs` and when the browser says it is
 * back online, `probe` is tried quietly; the first success runs `go`. Returns a stop.
 */
export function retryQuietly(probe: () => Promise<unknown>, go: () => void, everyMs = 5000): () => void {
  let stopped = false, busy = false;
  const tryOnce = () => {
    if (stopped || busy) return;
    busy = true;
    probe().then(() => { if (!stopped) { stop(); go(); } }, () => {}).finally(() => { busy = false; });
  };
  const timer = window.setInterval(tryOnce, everyMs);
  window.addEventListener("online", tryOnce);
  const stop = () => { stopped = true; clearInterval(timer); window.removeEventListener("online", tryOnce); };
  return stop;
}
