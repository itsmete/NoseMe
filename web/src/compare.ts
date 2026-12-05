// Before and after (F8, F9): where each side is drawn. Pure, no three.js, so the layout is tested under vitest.
// Before is always on the left and after on the right, in both layouts, so the labels never swap.

export type CompareMode = "single" | "side" | "curtain";
export type Side = "before" | "after";

export interface Rect { x: number; y: number; w: number; h: number }
/** One draw: the head as `side`, with the camera at `aspect`, into `viewport`, clipped to `scissor`. */
export interface Pass { side: Side; viewport: Rect; scissor: Rect; aspect: number }

/**
 * The draws for a canvas of w x h CSS pixels. `split` (0 to 1) is the curtain line from the left.
 * Side by side: two halves, each with its own aspect, so the head is not squeezed.
 * Curtain: one full view; before left of the line, after right of it, the same camera for both.
 */
export function layout(mode: CompareMode, w: number, h: number, split = 0.5): Pass[] {
  const full: Rect = { x: 0, y: 0, w, h };
  if (mode === "single") return [{ side: "after", viewport: full, scissor: full, aspect: w / h }];
  if (mode === "side") {
    const left = Math.floor(w / 2);
    const l: Rect = { x: 0, y: 0, w: left, h };
    const r: Rect = { x: left, y: 0, w: w - left, h };
    return [
      { side: "before", viewport: l, scissor: l, aspect: left / h },
      { side: "after", viewport: r, scissor: r, aspect: (w - left) / h },
    ];
  }
  const line = Math.round(clampSplit(split) * w);
  return [
    { side: "before", viewport: full, scissor: { x: 0, y: 0, w: line, h }, aspect: w / h },
    { side: "after", viewport: full, scissor: { x: line, y: 0, w: w - line, h }, aspect: w / h },
  ];
}

export const clampSplit = (s: number) => (Number.isFinite(s) ? Math.min(1, Math.max(0, s)) : 0.5);

/** The curtain line under a pointer at clientX over an element that starts at `left` and is `width` wide. */
export const splitAt = (clientX: number, left: number, width: number) => (width > 0 ? clampSplit((clientX - left) / width) : 0.5);

/** Keyboard on the curtain handle: arrows move 5 %, with Shift 1 %; Home and End go to the edges. Null: not ours. */
export function splitKey(split: number, key: string, shift = false): number | null {
  const step = shift ? 0.01 : 0.05;
  if (key === "ArrowLeft" || key === "ArrowDown") return clampSplit(split - step);
  if (key === "ArrowRight" || key === "ArrowUp") return clampSplit(split + step);
  if (key === "Home") return 0;
  if (key === "End") return 1;
  return null;
}
