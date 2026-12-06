// Camera helpers for the capture guide (capture.ts): the on-device limits, the camera request and the preview frames.
// Frames are measured in this tab only; nothing leaves it until the person keeps a shot, which then goes through the
// normal upload. The small camera sheet that lived here is gone: one guide on every device (design #342).
import type { Analysis } from "./analysis/analyze";
import type { PhotoSlot } from "./analysis/pose";
import { h } from "./dom";

// The server's QC limits (ml/src/noseme_ml/qc/settings.py): min_face_fraction, min_face_px, min_blur_score.
// The browser measures a little differently, so these only steer; the server stays the judge.
const MIN_FACE_FRACTION = 0.25;
const MIN_FACE_PX = 400;
export const MIN_SHARPNESS = 10;
export const TARGET: Record<PhotoSlot, number> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90 };
/** Shared with the capture guide (capture.ts): the face is large enough, and the light is even. */
export const bigEnough = (a: { faceFraction: number; facePx: number }) => a.faceFraction >= MIN_FACE_FRACTION && a.facePx >= MIN_FACE_PX;
const DARK = 0.25, BRIGHT = 0.85;
export const lightOk = (brightness: number) => brightness >= DARK && brightness <= BRIGHT;
export const CAMERA: MediaStreamConstraints = { video: { facingMode: "user", width: { ideal: 2560 }, height: { ideal: 1920 } }, audio: false };

/**
 * Asks the open camera for the largest size it has. Phones answer the first request with far less than they can
 * (TM's phone gave 478 × 850, about a tenth of ML's 1536 × 2048 test photos, #376), and a small photo makes a poor
 * head. Kept as is when the browser cannot tell or refuses.
 */
export async function largest(stream: MediaStream): Promise<void> {
  const track = stream.getVideoTracks()[0];
  const caps = track?.getCapabilities?.() as { width?: { max?: number }; height?: { max?: number } } | undefined;
  if (!track || !caps?.width?.max || !caps.height?.max) return;
  await track.applyConstraints({ width: { ideal: caps.width.max }, height: { ideal: caps.height.max } }).catch(() => {});
}

/** The preview frame as it is now, at full size. */
export function freeze(video: HTMLVideoElement): HTMLCanvasElement {
  const canvas = h("canvas") as HTMLCanvasElement;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);
  return canvas;
}

/** A frame as a JPEG (quality 0.92), kept in this tab only. */
export const jpeg = (canvas: HTMLCanvasElement) => new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));

/** A reading needs no more than analyzePhoto looks at; encoding 12 MP for every one slows a phone down. */
export const readScale = (width: number, height: number) => Math.min(1, 1024 / Math.max(width, height));

/** The frame's copy for a reading: `facePx` is turned back into the frame's own pixels by atFullSize. */
export async function reading(frame: HTMLCanvasElement, analyze: (image: Blob) => Promise<Analysis | null>): Promise<Analysis | null> {
  const scale = readScale(frame.width, frame.height);
  let small = frame;
  if (scale < 1) {
    small = h("canvas") as HTMLCanvasElement;
    small.width = Math.round(frame.width * scale);
    small.height = Math.round(frame.height * scale);
    const ctx = small.getContext("2d")!;
    ctx.imageSmoothingQuality = "high"; // or the copy reads up to 14 % sharper than the frame (main-rev1 on #422)
    ctx.drawImage(frame, 0, 0, small.width, small.height);
  }
  const image = await jpeg(small);
  return image ? atFullSize(await analyze(image), scale) : null;
}

export const atFullSize = (a: Analysis | null, scale: number): Analysis | null =>
  a && "facePx" in a ? { ...a, facePx: a.facePx / scale } : a;

/** Set once the browser refused the camera in this tab; the take buttons stay hidden from then on. */
export const cameraState = { refused: false };

/** Off where the browser gives no camera (no API, or a page without https other than localhost), or it was refused. */
export function cameraAvailable(nav: Partial<Navigator> = navigator, secure = window.isSecureContext, state = cameraState): boolean {
  return secure && !state.refused && typeof nav.mediaDevices?.getUserMedia === "function";
}

// Errors that will not go away in this tab: refused or blocked, no camera, or none that meets CAMERA. Others (another
// app holds the camera, an abort) are temporary, so the take buttons stay and the person can try again.
const LASTING = new Set(["NotAllowedError", "SecurityError", "NotFoundError", "OverconstrainedError"]);
export const lastingRefusal = (e: unknown) => LASTING.has((e as { name?: string } | null)?.name ?? "");

/** Asks for the camera; a lasting refusal is remembered for this tab. */
export function requestCamera(constraints: MediaStreamConstraints, nav: Navigator = navigator, state = cameraState): Promise<MediaStream> {
  return nav.mediaDevices.getUserMedia(constraints).catch((e: unknown) => { if (lastingRefusal(e)) state.refused = true; throw e; });
}
