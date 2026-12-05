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
const TARGET: Record<PhotoSlot, number> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90 };

/** Off where the browser gives no camera (no API, or a page without https other than localhost). */
export function cameraAvailable(nav: Partial<Navigator> = navigator, secure = window.isSecureContext): boolean {
  return secure && typeof nav.mediaDevices?.getUserMedia === "function";
}

/** What to tell the person about one frame, and whether it is good enough to count. */
export function guide(a: Analysis | null, slot: PhotoSlot): { good: boolean; text: string } {
  // MediaPipe loses a face turned about 80 degrees or more, so on a profile that is expected.
  if (!a || !("slot" in a)) return { good: false, text: slot.endsWith("90") ? t.camProfile : t.camNoFace };
  if (a.faceCount > 1) return { good: false, text: t.camOneFace };
  if (a.faceFraction < MIN_FACE_FRACTION || a.facePx < MIN_FACE_PX) return { good: false, text: t.camCloser };
  if (a.brightness < 0.25) return { good: false, text: t.camDark };
  if (a.brightness > 0.85) return { good: false, text: t.camBright };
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
export function cameraBox(slot: PhotoSlot, title: { label: string; hint: string }, analyze: (image: Blob) => Promise<Analysis | null>,
  keep: (file: File) => void, close: () => void): HTMLElement {
  const video = h("video", { class: "camera-view", autoplay: true, muted: true, playsinline: true }) as HTMLVideoElement;
  const text = h("p", { class: "camera-guide", role: "status" }, t.camStarting);
  const shotImg = h("img", { class: "camera-shot", alt: "", hidden: true }) as HTMLImageElement;
  const buttons = h("div", { class: "camera-actions" });
  const box = h("div", { class: "ask camera", role: "dialog", "aria-label": title.label },
    h("h3", {}, title.label), h("p", { class: "hint" }, title.hint), video, shotImg, text, buttons);
  let stream: MediaStream | null = null;
  let shot: Blob | null = null;
  let streak = 0;
  let stopped = false;

  const stop = () => {
    stopped = true;
    stream?.getTracks().forEach((track) => track.stop());
    if (shotImg.src) URL.revokeObjectURL(shotImg.src);
  };
  const frame = () => {
    const canvas = h("canvas") as HTMLCanvasElement;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d")!.drawImage(video, 0, 0);
    return new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));
  };
  const button = (label: string, onclick: () => void, ghost = false) => h("button", { class: ghost ? "ghost" : "", onclick }, label);
  const live = () => {
    shot = null;
    streak = 0;
    shotImg.hidden = true;
    video.hidden = false;
    buttons.replaceChildren(button(t.camShoot, () => void take()), button(t.close, () => { stop(); close(); }, true));
  };
  async function take() {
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
      button(t.close, () => { stop(); close(); }, true));
  }
  async function watch() {
    while (!stopped) {
      if (!box.isConnected && stream) return stop(); // the screen changed: never leave the camera on
      if (!shot && video.readyState >= 2) {
        const image = await frame();
        const reading = guide(image ? await analyze(image) : null, slot);
        if (stopped || shot) continue;
        streak = nextStreak(streak, reading.good);
        text.textContent = reading.good ? `${reading.text} (${streak}/${STREAK})` : reading.text;
        if (streak >= STREAK) await take();
      }
      await new Promise((ok) => setTimeout(ok, 300));
    }
  }

  live();
  navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false })
    .then((s) => {
      stream = s;
      if (stopped) return stop();
      video.srcObject = s;
      void watch();
    })
    .catch(() => { text.textContent = t.camDenied; buttons.replaceChildren(button(t.close, close, true)); });
  return box;
}
