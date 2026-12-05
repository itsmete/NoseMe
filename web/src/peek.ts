// "Orijinal" in the editor (design #307, drafts/tool-panel.html): while held, the nose eases to the original. Pure, no DOM.
// The blend only scales the values shown; the slider values and the undo stack never change.
import { isTextField, type Values } from "./editor-state";

export const PEEK_MS = 140; // the ease to the original and back
export const TAP_MS = 250; // a press shorter than this is a tap: show the hint
export const HINT_MS = 1800; // how long the hint stays

/** The values on screen: every tool value × (1 − peek). Peek 0 is the edit, 1 the original nose. */
export function shownValues(values: Values, peek: number): Values {
  if (peek <= 0) return values;
  return Object.fromEntries(Object.entries(values).map(([id, v]) => [id, v * (1 - Math.min(1, peek))]));
}

/** Peek `ms` after a move from `from` to `to` began, ease-out (cubic). Reduced motion: at `to` at once. */
export function peekAt(from: number, to: number, ms: number, reduced = false): number {
  const k = reduced ? 1 : Math.min(1, Math.max(0, ms / PEEK_MS));
  return k === 1 ? to : from + (to - from) * (1 - (1 - k) ** 3);
}

/** With no change there is nothing to compare with: the button is disabled. */
export const peekDisabled = (changeCount: number) => changeCount === 0;

/** The keys that matter for the O key, so the rule can be tested without a DOM. */
export interface PeekKey { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; repeat: boolean }

/** O presses Orijinal, but not in a text field, not with a modifier, and a held key's repeats are ignored. */
export function isPeekKey(e: PeekKey, field: string): boolean {
  return (e.key === "o" || e.key === "O") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !isTextField(field);
}

/** Every event that ends a hold, so the original can never stay on screen. */
export type Release = "pointerup" | "pointercancel" | "lostpointercapture" | "blur" | "keyup" | "disabled";

/** A key that holds Orijinal: "o" (either case), or Space or Enter on the button. Null for any other key. */
export type HoldKey = "o" | " " | "Enter";
export function holdKeyOf(key: string): HoldKey | null {
  return key === "o" || key === "O" ? "o" : key === " " || key === "Enter" ? key : null;
}

/** `key` is the key that started the hold, null for a pointer. */
export interface Hold { down: boolean; since: number; key: HoldKey | null }
export const idle: Hold = { down: false, since: 0, key: null };

/** A keyup ends a hold if it is the key that started it, wherever the focus is now. */
export const endsHold = (h: Hold, key: string) => h.down && h.key !== null && holdKeyOf(key) === h.key;

/**
 * One press or release at `at` ms; `key` is the pressing key, none for a pointer. `hint` is true when the user let go
 * of a tap (pointerup or keyup), not on a cancel.
 */
export function hold(h: Hold, ev: "press" | Release, at: number, disabled = false, key: HoldKey | null = null): { hold: Hold; hint: boolean } {
  if (ev === "press") return { hold: h.down || disabled ? h : { down: true, since: at, key }, hint: false };
  if (!h.down) return { hold: h, hint: false };
  return { hold: idle, hint: (ev === "pointerup" || ev === "keyup") && at - h.since < TAP_MS };
}
