// The video editor's decisions (drafts/upload.html openVideoEditor, MC 6 Dec), kept apart from its DOM (video-edit.ts)
// so they can be tested alone: the kept part of the strip, the frames picked for each pose, and the lines under them.
import type { Analysis } from "./analysis/analyze";
import { frameTimes, nearestFrame } from "./analysis/assist";
import { MEASURED_YAW, shownDegrees, type PhotoSlot } from "./analysis/pose";
import { slotText, t } from "./strings";
import { REQUIRED_SLOTS } from "./types";
import { STEPS } from "./upload-view";

/** "0:07": the time under the picture and on the range line. */
export const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** The part kept when the editor opens: the whole video, or its first `max` seconds when it is longer. */
export const firstPart = (dur: number, max: number) => ({ a: 0, b: Math.min(dur, max) });

/** The strip's twelve pictures, one from the middle of each cell. */
export const stripTimes = (dur: number, n = 12) => Array.from({ length: n }, (_, i) => (dur * (i + 0.5)) / n);

/** The frames the search reads: spread over the kept part as the tile's search spreads them over the video. */
export const searchTimes = (a: number, b: number, n = 24) => frameTimes(b - a, n).map((s) => a + s);

/** What a press on the strip holds: an end of the kept part, the part itself, or the rest of the strip (a seek). */
export type Grip = "a" | "b" | "part" | "seek";

/**
 * The kept part and the play head after a drag to `at` seconds. An end never leaves less than a second or more than
 * `max`; the part moves whole within the video; a seek only moves the play head. `from` is the part when the press began.
 */
export function drag(grip: Grip, at: number, from: { a: number; b: number; t0: number }, dur: number, max: number): { a: number; b: number; now: number } {
  const x = Math.max(0, Math.min(dur, at));
  let { a, b } = from;
  if (grip === "a") {
    a = Math.max(0, Math.min(x, b - 1));
    if (b - a > max) a = b - max;
    return { a, b, now: a };
  }
  if (grip === "b") {
    b = Math.min(dur, Math.max(x, a + 1));
    if (b - a > max) b = a + max;
    return { a, b, now: b };
  }
  if (grip === "part") {
    const d = Math.max(-a, Math.min(dur - b, x - from.t0));
    return { a: a + d, b: b + d, now: a + d };
  }
  return { a, b, now: x };
}

/** The kept part's line, "0:01 – 0:05 · 4 sn": both ends and the length rounded the same way, so they always agree
 *  (main-rev2 on #475: a floored end beside a rounded length read "0:00 – 0:05 · 6 sn"). */
export function rangeParts(a: number, b: number): [string, string, number] {
  const from = Math.round(a), to = Math.round(b);
  return [mmss(from), mmss(to), to - from];
}

/** "Bu bölümü yükle" shows once the strip is cut, and only where the browser can record the part. */
export const trimShown = (a: number, b: number, dur: number, canClip: boolean) => canClip && (a > 0.05 || b < dur - 0.05);

/** The line at the strip's end: the limit, or that the part is over it. */
export function limitLine(a: number, b: number, max: number): { text: string; over: boolean } {
  const over = b - a > max + 0.01;
  return { text: over ? t.videoEdit.over(Math.round(b - a), max) : t.videoEdit.limit(max), over };
}

/** How far from its pose a frame may be and still be our pick, in the degrees MediaPipe reads (the draft's TOL). */
export const TOL: Record<PhotoSlot, number> = { front: 8, right45: 10, left45: 10, right90: 18, left90: 18 };

/** Our pick for each pose: the frame the tile's search would take (nearestFrame), when it is close enough. */
export function autoPicks(measured: (Analysis | null)[]): Partial<Record<PhotoSlot, number>> {
  const picks: Partial<Record<PhotoSlot, number>> = {};
  for (const slot of STEPS) {
    const i = nearestFrame(measured, slot);
    const a = i === null ? null : measured[i];
    if (a && "angles" in a && Math.abs(a.angles.yaw - MEASURED_YAW[slot]) <= TOL[slot]) picks[slot] = i!;
  }
  return picks;
}

/** A pick comes ticked when its slot has no photo yet; a hand pick always does. */
export const ticked = (filled: boolean, hand = false) => hand || !filled;

/** The line under a pose's card: angle, time and "elle" for a pick; else whether the slot has a photo anyway. */
export function cardNote(slot: PhotoSlot, pick: { yaw: number | null; time: number; hand: boolean } | null, filled: boolean): string {
  if (!pick) return filled ? t.videoEdit.hasPhoto : t.videoEdit.autoNone;
  return [pick.yaw === null ? "" : t.videoEdit.angle(shownDegrees(pick.yaw, slot)), mmss(pick.time), pick.hand ? t.videoEdit.byHand : ""].filter(Boolean).join(" · ");
}

/** After a search: the required poses with neither a pick nor a photo, said in one line; empty when none. */
export function missingLine(picked: (slot: PhotoSlot) => boolean, filled: (slot: PhotoSlot) => boolean): string {
  const miss = (REQUIRED_SLOTS as readonly PhotoSlot[]).filter((s) => !picked(s) && !filled(s));
  return miss.length ? t.videoEdit.autoMissing(miss.map((s) => slotText[s].label).join(", ")) : "";
}

/** "Seçilenleri ekle (2)". */
export const useLabel = (n: number) => t.videoEdit.autoUse + (n ? ` (${n})` : "");

/** The poses a search of the whole video found nothing for: like the tile's search in vain, the tile then stops
 *  offering "Videodan kare seç" for this video (MC, #150). A search of a cut part says nothing about the rest. */
export function spentSlots(picks: Partial<Record<PhotoSlot, number>>, a: number, b: number, dur: number): PhotoSlot[] {
  return a <= 0.05 && b >= dur - 0.05 ? STEPS.filter((s) => picks[s] === undefined) : [];
}
