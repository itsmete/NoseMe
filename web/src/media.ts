// Checks a picked file against GET /api/v1/limits, and shrinks a big photo or clips a long video in the browser
// before the upload (docs/DECISIONS.md row 13). Nothing leaves the browser here.
import type { Limits, Slot } from "./types";

const EXT_TYPES: Record<string, string> = {
  jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", heic: "image/heic", heif: "image/heic",
  mp4: "video/mp4", mov: "video/quicktime",
};

/** The file's type; browsers outside Apple often give HEIC an empty type, so fall back to the extension. */
export function fileType(file: { name: string; type: string }): string {
  if (file.type === "image/heif") return "image/heic";
  return file.type || EXT_TYPES[file.name.split(".").pop()?.toLowerCase() ?? ""] || "";
}

export type Check =
  | { kind: "ok" }
  | { kind: "wrong_type" }
  | { kind: "photo_too_big" }
  | { kind: "video_too_big"; seconds: number };

/** What to do with a file before the upload. `seconds` is the video length, or null when unknown. */
export function checkFile(
  file: { name: string; type: string; size: number }, slot: Slot, limits: Limits, seconds: number | null,
): Check {
  const lim = slot === "video" ? limits.video : limits.photo;
  if (!lim.types.includes(fileType(file))) return { kind: "wrong_type" };
  if (slot !== "video") return file.size > lim.max_bytes ? { kind: "photo_too_big" } : { kind: "ok" };
  const tooLong = seconds !== null && seconds > limits.video.max_seconds + 0.05;
  return tooLong || file.size > lim.max_bytes ? { kind: "video_too_big", seconds: seconds ?? 0 } : { kind: "ok" };
}

/**
 * JPEG under maxBytes: lower the quality first, then the size. Throws if the browser cannot decode the file.
 * The re-encode drops all EXIF, including the focal length that the head fitter (#7) uses as its starting focal;
 * without it the fitter falls back to 26 mm. That is fine: this runs only over the limit (20 MB), and phone photos are 2 to 8 MB.
 */
export async function compressPhoto(file: File, maxBytes: number): Promise<File> {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  let scale = Math.min(1, 4096 / Math.max(bitmap.width, bitmap.height));
  try {
    for (let round = 0; round < 8; round++) {
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(bitmap.width * scale);
      canvas.height = Math.round(bitmap.height * scale);
      canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      for (const quality of [0.92, 0.85, 0.75]) {
        const blob = await new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/jpeg", quality));
        if (blob && blob.size <= maxBytes) return new File([blob], "photo.jpg", { type: "image/jpeg" });
      }
      scale *= 0.75;
    }
  } finally {
    bitmap.close();
  }
  throw new Error("compress");
}

/** Video length in seconds, or null when the browser cannot read it. */
export function videoSeconds(file: File): Promise<number | null> {
  return new Promise((done) => {
    const video = document.createElement("video");
    const url = URL.createObjectURL(file);
    const end = (s: number | null) => (URL.revokeObjectURL(url), done(s));
    video.preload = "metadata";
    video.onloadedmetadata = () => end(Number.isFinite(video.duration) ? video.duration : null);
    video.onerror = () => end(null);
    video.src = url;
  });
}

type CaptureVideo = HTMLVideoElement & { captureStream?: () => MediaStream };

export function canClip(): boolean {
  return typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("video/mp4")
    && "captureStream" in HTMLVideoElement.prototype;
}

/**
 * How to bring a too big video under the limits. Short enough but too big: compress and keep every second.
 * Too long, or length unknown: clip to the limit (that also shrinks it). `seconds` is what clipVideo records.
 */
export function videoFix(seconds: number, maxSeconds: number): { mode: "compress" | "clip"; seconds: number } {
  // clipVideo stops 0.2 s early, so add it back to keep the whole video.
  if (seconds > 0 && seconds <= maxSeconds) return { mode: "compress", seconds: seconds + 0.2 };
  return { mode: "clip", seconds: maxSeconds };
}

/** Bits per second that should keep `seconds` of video safely under `maxBytes`. */
export function clipBitrate(maxBytes: number, seconds: number): number {
  return Math.min(8_000_000, Math.floor((maxBytes * 8 * 0.85) / seconds));
}

/**
 * `seconds` of the video from `start` (the first seconds by default; the video editor's kept part) as MP4, recorded
 * in real time, so it takes `seconds` to run. The recorder only aims at a bitrate, so a result over `maxBytes` is
 * recorded once more, lower. Throws if that fails too.
 */
export async function clipVideo(
  file: File, seconds: number, maxBytes: number, onProgress: (done: number) => void = () => {}, start = 0,
): Promise<File> {
  // Stop a little early: the recorder runs a few frames past the timer.
  const length = Math.max(1, seconds - 0.2);
  const bits = clipBitrate(maxBytes, seconds);
  let out = await record(file, length, bits, onProgress, start);
  if (out.size > maxBytes) out = await record(file, length, Math.floor((bits * maxBytes * 0.85) / out.size), onProgress, start);
  if (out.size > maxBytes) throw new Error("clip");
  return out;
}

/** Rejects when a browser stalls (play or the recorder never answers), so the person is never left waiting. */
export function within<T>(work: Promise<T>, ms: number): Promise<T> {
  return new Promise((ok, fail) => {
    const timer = setTimeout(() => fail(new Error("timeout")), ms);
    work.then(ok, fail).finally(() => clearTimeout(timer));
  });
}

async function record(file: File, seconds: number, bits: number, onProgress: (done: number) => void, start = 0): Promise<File> {
  const video = document.createElement("video") as CaptureVideo;
  const url = URL.createObjectURL(file);
  video.src = url;
  video.muted = true;
  video.playsInline = true;
  video.ontimeupdate = () => onProgress(Math.min(seconds, Math.max(0, video.currentTime - start)));
  // Both released in `finally`, even on a stalled or timed-out take: a capture stream run on is a live camera-less
  // pipeline, and a recorder never stopped keeps it open (DK R).
  let stream: MediaStream | undefined;
  let recorder: MediaRecorder | undefined;
  try {
    if (start > 0) { // the kept part begins later: go there before the recording starts
      await within(new Promise((ok, fail) => { video.onloadedmetadata = ok; video.onerror = fail; }), 8000);
      await within(new Promise((ok) => { video.onseeked = ok; video.currentTime = start; }), 8000);
    }
    await within(video.play(), 8000);
    stream = video.captureStream!();
    stream.getAudioTracks().forEach((track) => stream!.removeTrack(track)); // no sound: voices can carry names
    recorder = new MediaRecorder(stream, { mimeType: "video/mp4", videoBitsPerSecond: bits });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => chunks.push(e.data);
    const stopped = new Promise((ok) => (recorder!.onstop = ok));
    recorder.start();
    await new Promise((ok) => { setTimeout(ok, seconds * 1000); video.onended = ok; });
    if (video.currentTime <= start) throw new Error("stalled"); // nothing played, the recording would be empty
    recorder.stop();
    await within(stopped, 8000);
    return new File(chunks, "video.mp4", { type: "video/mp4" });
  } finally {
    video.pause();
    URL.revokeObjectURL(url);
    if (recorder && recorder.state !== "inactive") try { recorder.stop(); } catch { /* already stopping */ }
    stream?.getTracks().forEach((track) => track.stop());
  }
}
