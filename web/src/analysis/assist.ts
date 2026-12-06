// Help instead of an error: take a missing or blurry photo from the person's own video, retry after a network drop.
import { within } from "../media";
import type { Slot } from "../types";
import type { Analysis } from "./analyze";
import { MEASURED_YAW, otherSide, shownDegrees, type PhotoSlot } from "./pose";

/** Codes that a frame from the video can fix: the slot is empty, or its photo is blurry. */
/**
 * A frame from the video stands in for a missing or weak photo (drafts/upload.html for the required slots; MC via TM,
 * 6 Dec: the profiles too): offered on a photo slot that is empty, has any warning ("Kullanılabilir") or is marked
 * "Uygun değil" (`unusable`), but only once per video: `tried` says this slot already searched the current video
 * (MC, #150).
 */
export function frameWanted(slot: Slot, filled: boolean, codes: string[], unusable = false, tried = false): slot is PhotoSlot {
  return !tried && slot !== "video" && (!filled || unusable || codes.some((code) => code !== "missing_photo"));
}

/** Target head angle per slot, sign as in pose.ts (negative: the right cheek shows). */
export const TARGET_YAW: Record<PhotoSlot, number> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90 };

/** Indexes of frames whose angle can be read: the strip shows only these. */
export function readableFrames(frames: (Analysis | null)[]): number[] {
  return frames.flatMap((a, i) => (a && "angles" in a ? [i] : []));
}

/** Index of the frame nearest the slot's target angle, or null when no angle can be read. */
export function nearestFrame(frames: (Analysis | null)[], slot: PhotoSlot): number | null {
  let best: { i: number; gap: number } | null = null;
  for (const i of readableFrames(frames)) {
    const gap = Math.abs((frames[i] as { angles: { yaw: number } }).angles.yaw - MEASURED_YAW[slot]); // as the guide aims
    if (!best || gap < best.gap) best = { i, gap };
  }
  return best?.i ?? null;
}

/** "Baş açısı 41°, hedef 45°" in whole degrees, and whether it is within 5° of the measured target (the tick), as the
 * capture guide judges it; the label keeps the real target. */
export function frameAngle(yaw: number, slot: PhotoSlot): { deg: number; target: number; close: boolean; otherSide?: true } {
  return { deg: shownDegrees(yaw, slot), target: Math.abs(TARGET_YAW[slot]), close: Math.abs(yaw - MEASURED_YAW[slot]) <= 5,
    ...(otherSide(yaw, slot) ? { otherSide: true as const } : {}) };
}

/** "Modeli oluştur" stays off while any slot waits for a retry. */
export const retryPending = (slots: { retry?: unknown }[]) => slots.some((s) => !!s.retry);

/** `count` moments spread over the video, never the very first or last frame (often black or cut). */
export function frameTimes(duration: number, count: number): number[] {
  if (!(duration > 0) || count < 1) return [];
  return Array.from({ length: count }, (_, i) => (duration * (i + 1)) / (count + 1));
}

/** Only a lost connection is worth a retry: the server's own answers (too big, wrong type) would repeat. */
export function retryable(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { code?: unknown }).code === "network";
}

/** Still images from the video at `times`, as JPEG, in this tab only. */
/** Longest wait for the video to load or seek; a codec the browser cannot play otherwise hangs the slot. */
export const FRAME_WAIT_MS = 8000;

export async function videoFrames(file: Blob, times: number[]): Promise<{ time: number; image: Blob }[]> {
  const video = document.createElement("video");
  const url = URL.createObjectURL(file);
  video.src = url;
  video.muted = true;
  video.playsInline = true;
  try {
    await within(new Promise((ok, fail) => { video.onloadeddata = ok; video.onerror = fail; }), FRAME_WAIT_MS);
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const out = [];
    for (const time of times) {
      await within(new Promise((ok) => { video.onseeked = ok; video.currentTime = time; }), FRAME_WAIT_MS);
      canvas.getContext("2d")!.drawImage(video, 0, 0);
      const image = await new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));
      if (image) out.push({ time, image });
    }
    return out;
  } finally {
    video.removeAttribute("src");
    URL.revokeObjectURL(url);
  }
}

/**
 * The upload screen's one frame search (the tile's "Videodan kare seç" and the video editor): frames of the video at
 * `times`, each read with `analyze`, one by one. `going` is asked before each read and after the last, with the count
 * read so far; false stops the search (Vazgeç, the sheet closed) and the answer is null.
 */
export async function readFrames(file: Blob, times: number[], analyze: (image: Blob) => Promise<Analysis | null>,
  going: (n: number, total: number) => boolean): Promise<{ time: number; image: Blob; analysis: Analysis | null }[] | null> {
  const frames = await videoFrames(file, times);
  const out: { time: number; image: Blob; analysis: Analysis | null }[] = [];
  for (const f of frames) {
    if (!going(out.length, frames.length)) return null;
    out.push({ ...f, analysis: await analyze(f.image) });
  }
  return going(out.length, frames.length) ? out : null;
}
