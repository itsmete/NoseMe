// Guided webcam capture for one photo slot. Frames are measured in this tab only; nothing leaves it until the
// person keeps a shot, which then goes through the normal upload. The look lives in the camera-* CSS classes.
import type { Analysis } from "./analysis/analyze";
import { slotForYaw, type PhotoSlot } from "./analysis/pose";
import { h } from "./dom";
import { t } from "./strings";

/** Good readings in a row before the automatic shot. */
export const STREAK = 3;
// The server's QC limits (ml/src/noseme_ml/qc/settings.py): min_face_fraction, min_face_px, min_blur_score.
// The browser measures a little differently, so these only steer; the server stays the judge.
const MIN_FACE_FRACTION = 0.25;
const MIN_FACE_PX = 400;
const MIN_SHARPNESS = 10;
export const TARGET: Record<PhotoSlot, number> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90 };
/** Shared with the capture guide (capture.ts): the face is large enough, and the light is even. */
export const bigEnough = (a: { faceFraction: number; facePx: number }) => a.faceFraction >= MIN_FACE_FRACTION && a.facePx >= MIN_FACE_PX;
const DARK = 0.25, BRIGHT = 0.85;
export const lightOk = (brightness: number) => brightness >= DARK && brightness <= BRIGHT;
export const CAMERA: MediaStreamConstraints = { video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false };

/** One preview frame as a JPEG, measured and kept in this tab only. */
export function grab(video: HTMLVideoElement): Promise<Blob | null> {
  const canvas = h("canvas") as HTMLCanvasElement;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);
  return new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));
}

/** Off where the browser gives no camera (no API, or a page without https other than localhost). */
export function cameraAvailable(nav: Partial<Navigator> = navigator, secure = window.isSecureContext): boolean {
  return secure && typeof nav.mediaDevices?.getUserMedia === "function";
}

/** What to tell the person about one frame, and whether it is good enough to count. */
export function guide(a: Analysis | null, slot: PhotoSlot): { good: boolean; text: string } {
  // MediaPipe loses a face turned about 80 degrees or more, so on a profile that is expected.
  if (!a || !("slot" in a)) return { good: false, text: slot.endsWith("90") ? t.camProfile : t.camNoFace };
  if (a.faceCount > 1) return { good: false, text: t.camOneFace };
  if (!bigEnough(a)) return { good: false, text: t.camCloser };
  if (a.brightness < DARK) return { good: false, text: t.camDark };
  if (a.brightness > BRIGHT) return { good: false, text: t.camBright };
  if (slotForYaw(a.angles.yaw) !== slot) {
    // Negative yaw: the right cheek shows, the person turned to their left. Too far right? Turn left.
    return { good: false, text: a.angles.yaw > TARGET[slot] ? t.camTurnLeft : t.camTurnRight };
  }
  if (a.sharpness < MIN_SHARPNESS) return { good: false, text: t.camSteady };
  return { good: true, text: t.camHold };
}

/** The next count of good readings in a row. */
export const nextStreak = (streak: number, good: boolean) => (good ? streak + 1 : 0);

/**
 * The camera box. `keep` gets the chosen shot; `close` is called after the camera has stopped.
 * `analyze` measures one frame. The box stops the camera by itself once it leaves the page.
 */
/** What a key does in the camera layer: Esc closes it, but only while it is open and on the page. */
export function cameraKey(key: string, open: { stopped: boolean; onPage: boolean }): "close" | null {
  return key === "Escape" && !open.stopped && open.onPage ? "close" : null;
}

/** The line under the view: the guidance, or "İyi okuma n / 3" while the readings are good. */
export const readingText = (reading: { good: boolean; text: string }, streak: number) =>
  reading.good ? t.reading(Math.min(streak, STREAK)) : reading.text;

export function cameraBox(slot: PhotoSlot, label: string, analyze: (image: Blob) => Promise<Analysis | null>,
  keep: (file: File) => void, close: () => void, pick: (file: File) => void): HTMLElement {
  const video = h("video", { class: "camera-view", autoplay: true, muted: true, playsinline: true }) as HTMLVideoElement;
  const text = h("p", { class: "camera-guide", role: "status" }, t.camStarting);
  const shotImg = h("img", { class: "camera-shot", alt: "", hidden: true }) as HTMLImageElement;
  const buttons = h("div", { class: "camera-actions" });
  const box = h("div", { class: "ask camera", role: "dialog", "aria-label": t.webcamTitle(label) },
    h("h3", {}, t.webcamTitle(label)), h("p", { class: "hint" }, t.webcamLead(label)), video, shotImg, text, buttons);
  const file = h("input", { type: "file", accept: "image/*", hidden: true, onchange: (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) { stop(); pick(f); }
  } }) as HTMLInputElement;
  const onKey = (e: KeyboardEvent) => {
    if (cameraKey(e.key, { stopped, onPage: box.isConnected }) === "close") { stop(); close(); }
  };
  document.addEventListener("keydown", onKey);
  let stream: MediaStream | null = null;
  let shot: Blob | null = null;
  let streak = 0;
  let stopped = false;

  // Checked on its own clock, so leaving the page stops the camera at once, even during a slow first reading,
  // and also when no stream ever opened (camera refused): then the Esc listener goes too.
  const guard = setInterval(() => { if (!box.isConnected) stop(); }, 200);
  const stop = () => {
    stopped = true;
    clearInterval(guard);
    document.removeEventListener("keydown", onKey);
    stream?.getTracks().forEach((track) => track.stop());
    if (shotImg.src) URL.revokeObjectURL(shotImg.src);
  };
  const frame = () => grab(video);
  const button = (label: string, onclick: () => void, ghost = false) => h("button", { class: ghost ? "ghost" : "", onclick }, label);
  const closeButton = () => button(t.closeCamera, () => { stop(); close(); }, true);
  const fileButton = () => h("span", {}, file, button(t.orFile, () => file.click(), true));
  const live = () => {
    shot = null;
    streak = 0;
    shotImg.hidden = true;
    video.hidden = false;
    buttons.replaceChildren(button(t.camShoot, () => void take()), fileButton(), closeButton());
  };
  async function take() {
    if (video.readyState < 2) return void (text.textContent = t.camStarting); // no frame yet: say so
    text.textContent = t.shotIn;
    const image = await frame();
    if (!image || stopped) return;
    shot = image;
    if (shotImg.src) URL.revokeObjectURL(shotImg.src);
    shotImg.src = URL.createObjectURL(image);
    shotImg.hidden = false;
    video.hidden = true;
    text.textContent = t.camTaken;
    buttons.replaceChildren(
      button(t.useShot, () => { stop(); keep(new File([image], `${slot}-camera.jpg`, { type: "image/jpeg" })); }),
      button(t.retake, live, true),
      fileButton(), closeButton());
  }
  async function watch() {
    while (!stopped) {
      if (!shot && video.readyState >= 2) {
        const image = await frame();
        const reading = guide(image ? await analyze(image) : null, slot);
        if (stopped || shot) continue;
        streak = nextStreak(streak, reading.good);
        text.textContent = readingText(reading, streak);
        if (streak >= STREAK) await take();
      }
      await new Promise((ok) => setTimeout(ok, 300));
    }
  }

  live();
  navigator.mediaDevices.getUserMedia(CAMERA)
    .then((s) => {
      stream = s;
      if (stopped) return stop();
      video.srcObject = s;
      void watch();
    })
    .catch(() => { text.textContent = t.camDenied; buttons.replaceChildren(fileButton(), closeButton()); });
  return box;
}
