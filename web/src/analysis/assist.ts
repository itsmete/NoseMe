// Help instead of an error: take a missing or blurry photo from the person's own video, retry after a network drop.
import type { Slot } from "../types";
import type { Analysis } from "./analyze";
import type { PhotoSlot } from "./pose";

/** Codes that a frame from the video can fix: the slot is empty, or its photo is blurry. */
const FIXABLE = new Set(["missing_photo", "blurry"]);

export function frameWanted(slot: Slot, filled: boolean, codes: string[]): slot is PhotoSlot {
  return slot !== "video" && (!filled || codes.some((code) => FIXABLE.has(code)));
}

/** `count` moments spread over the video, never the very first or last frame (often black or cut). */
export function frameTimes(duration: number, count: number): number[] {
  if (!(duration > 0) || count < 1) return [];
  return Array.from({ length: count }, (_, i) => (duration * (i + 1)) / (count + 1));
}

/** The sharpest frame whose head angle matches `slot` with exactly one face, or null when none does. */
export function bestFrame(frames: { time: number; analysis: Analysis | null }[], slot: PhotoSlot): number | null {
  let best: { time: number; sharpness: number } | null = null;
  for (const { time, analysis: a } of frames) {
    if (!a || !("slot" in a) || a.faceCount !== 1 || a.slot !== slot) continue;
    if (!best || a.sharpness > best.sharpness) best = { time, sharpness: a.sharpness };
  }
  return best?.time ?? null;
}

/** Only a lost connection is worth a retry: the server's own answers (too big, wrong type) would repeat. */
export function retryable(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { code?: unknown }).code === "network";
}

/** Still images from the video at `times`, as JPEG, in this tab only. */
export async function videoFrames(file: Blob, times: number[]): Promise<{ time: number; image: Blob }[]> {
  const video = document.createElement("video");
  const url = URL.createObjectURL(file);
  video.src = url;
  video.muted = true;
  video.playsInline = true;
  try {
    await new Promise((ok, fail) => { video.onloadeddata = ok; video.onerror = fail; });
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const out = [];
    for (const time of times) {
      await new Promise((ok) => { video.onseeked = ok; video.currentTime = time; });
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
