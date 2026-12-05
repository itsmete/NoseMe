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

/**
 * Vertical field of view for a side-by-side pane. A pane narrower than tall would cut a profile at the
 * views.json fov, so the fov grows until the pane shows as much across as views.json shows up and down.
 * A square or wide pane keeps the fov.
 */
export function paneFov(fovDeg: number, aspect: number): number {
  if (!(aspect > 0) || aspect >= 1) return fovDeg;
  const half = (fovDeg * Math.PI) / 360;
  return (360 / Math.PI) * Math.atan(Math.tan(half) / aspect);
}

/** The curtain stays this far (CSS px) from the edges, so its handle can always be grabbed again. */
export const CURTAIN_MARGIN = 24;

/** The curtain kept inside the margins of a canvas w px wide; the middle when it is too narrow to move. */
export function keepInside(split: number, w: number, margin = CURTAIN_MARGIN): number {
  if (!(w > 2 * margin)) return 0.5;
  return Math.min(1 - margin / w, Math.max(margin / w, clampSplit(split)));
}

/** A label needs this much room (CSS px) in its own pane, or it would sit over the other side. */
export const LABEL_ROOM = 96;

/** Which labels fit their pane. Side by side both halves have room; the curtain can leave one side too thin. */
export function labelsShown(mode: CompareMode, split: number, w: number): { before: boolean; after: boolean } {
  if (mode === "single") return { before: false, after: false };
  const cut = mode === "side" ? 0.5 : clampSplit(split);
  return { before: cut * w >= LABEL_ROOM, after: (1 - cut) * w >= LABEL_ROOM };
}
