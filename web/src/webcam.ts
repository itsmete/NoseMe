// Guided webcam capture for one photo slot. Frames are measured in this tab only; nothing leaves it until the
// person keeps a shot, which then goes through the normal upload. The look lives in the camera-* CSS classes.
import type { Analysis } from "./analysis/analyze";
import { slotForYaw, type PhotoSlot } from "./analysis/pose";
import { autoStep, HOLD_RING, IDLE, reading, rearm, type Act } from "./autoshot";
import { h } from "./dom";
import { playShutter, playTick, unlockSound } from "./shutter";
import { t } from "./strings";

// The server's QC limits (ml/src/noseme_ml/qc/settings.py): min_face_fraction, min_face_px, min_blur_score.
// The browser measures a little differently, so these only steer; the server stays the judge.
const MIN_FACE_FRACTION = 0.25;
const MIN_FACE_PX = 400;
const MIN_SHARPNESS = 10;
export const TARGET: Record<PhotoSlot, number> = { front: 0, right45: -45, left45: 45, right90: -90, left90: 90 };
/** Shared with the capture guide (capture.ts): the face is large enough, and the light is even. */
export const bigEnough = (a: { faceFraction: number; facePx: number }) => a.faceFraction >= MIN_FACE_FRACTION && a.facePx >= MIN_FACE_PX;
const DARK = 0.25, BRIGHT = 0.85;
export const sharpEnough = (a: { sharpness: number }) => a.sharpness >= MIN_SHARPNESS;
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
  if (!sharpEnough(a)) return { good: false, text: t.camSteady };
  return { good: true, text: t.camHold };
}

/**
 * The camera box. `keep` gets the chosen shot; `close` is called after the camera has stopped.
 * `analyze` measures one frame. The box stops the camera by itself once it leaves the page.
 */
/** What a key does in the camera layer: Esc closes it, but only while it is open and on the page. */
export function cameraKey(key: string, open: { stopped: boolean; onPage: boolean }): "close" | null {
  return key === "Escape" && !open.stopped && open.onPage ? "close" : null;
}

/** The line under the view: the guidance, or "Böyle kalın" while a pose is held. */
export const autoText = (reading: { good: boolean; text: string }, act: Act) =>
  act.kind === "hold" ? t.camHold : reading.text;

/** The line when aiming starts again (Yeniden çek): the last guidance, but never "Böyle kalın", as the hold starts
 * over; before any reading, "Kamera açılıyor". */
export const aimLine = (last: { good: boolean; text: string } | null) => (!last ? t.camStarting : last.good ? "" : last.text);

/** On a profile view the reader cannot see, only the manual shutter shoots, so "Şimdi çek" leads (dark, focused). */
export const shutterLeads = (a: Analysis | null, slot: PhotoSlot) => slot.endsWith("90") && (!a || !("slot" in a));

export function cameraBox(slot: PhotoSlot, label: string, analyze: (image: Blob) => Promise<Analysis | null>,
  keep: (file: File) => void, close: () => void, pick: (file: File) => void): HTMLElement {
  const video = h("video", { class: "camera-view", autoplay: true, muted: true, playsinline: true }) as HTMLVideoElement;
  const text = h("p", { class: "camera-guide", role: "status" }, t.camStarting);
  const shotImg = h("img", { class: "camera-shot", alt: "", hidden: true }) as HTMLImageElement;
  const buttons = h("div", { class: "camera-actions" });
  const ring = h("span", { class: "camera-hold", "aria-hidden": "true" });
  ring.insertAdjacentHTML("afterbegin", HOLD_RING);
  const flash = h("span", { class: "camera-flash" });
  const box = h("div", { class: "ask camera", role: "dialog", "aria-label": t.webcamTitle(label) },
    h("h3", {}, t.webcamTitle(label)), h("p", { class: "hint" }, t.webcamLead(label)), video, shotImg, ring, text, buttons, flash);
  unlockSound(); // runs inside the tap on Kamerayla çek, so iOS lets the shutter sound play later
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
  let auto = IDLE, shoot: HTMLElement | null = null, last: { good: boolean; text: string } | null = null;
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
    auto = rearm(performance.now()); // a new aim never shoots at once
    shotImg.hidden = true;
    video.hidden = false;
    text.textContent = aimLine(last); // not "Çekildi" until the next reading
    shoot = button(t.camShoot, () => { unlockSound(); void take(); });
    buttons.replaceChildren(shoot, fileButton(), closeButton());
  };
  // `ready` is the frame that just passed the automatic hold. Every shot, automatic or not, waits for Kullan (row 23).
  async function take(ready?: Blob) {
    if (video.readyState < 2) return void (text.textContent = t.camStarting); // no frame yet: say so
    text.textContent = t.shotIn;
    const image = ready ?? await frame();
    if (!image || stopped) return;
    shot = image;
    ring.className = "camera-hold";
    playShutter();
    flash.classList.remove("go");
    void flash.offsetWidth; // restart the flash
    flash.classList.add("go");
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
        const a = image ? await analyze(image) : null;
        if (stopped || shot) continue;
        const g = last = guide(a, slot);
        const step = autoStep(auto, reading(a, g.good), performance.now());
        const fresh = step.act.kind === "hold" && step.act.since !== auto.holdSince; // a new hold, or one restarted
        if (fresh) { playTick(); ring.className = "camera-hold"; void ring.offsetWidth; } // restart the ring
        auto = step.state;
        text.textContent = autoText(g, step.act);
        const lead = shutterLeads(a, slot);
        if (shoot && lead !== shoot.classList.contains("btn-primary")) {
          shoot.className = lead ? "btn btn-primary" : "";
          if (lead) shoot.focus();
        }
        ring.className = `camera-hold${step.act.kind === "hold" ? " holding" : ""}`;
        if (step.act.kind === "shoot") await take(image ?? undefined);
      }
      await new Promise((ok) => setTimeout(ok, auto.holdSince !== null ? 100 : 300)); // read faster while a hold runs
    }
  }

  live();
  requestCamera(CAMERA)
    .then((s) => {
      stream = s;
      if (stopped) return stop();
      video.srcObject = s;
      void watch();
    })
    .catch(() => { text.textContent = t.camDenied; buttons.replaceChildren(fileButton(), closeButton()); });
  return box;
}
