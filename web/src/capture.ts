// Capture guide (web/design/drafts/capture.html, #139): the one dark screen. The three required shots one after
// another, with the pose outline, the on-device checks of webcam.ts and a shutter that always works. Shown only
// where the browser gives a camera (DECISIONS row 20); frames are measured in this tab and never leave it. The
// kept shots go to the upload screen, which uploads them as if they were picked there.
import { analyzePhoto, type Analysis } from "./analysis/analyze";
import type { PhotoSlot } from "./analysis/pose";
import { h } from "./dom";
import { t } from "./strings";
import { REQUIRED_SLOTS } from "./types";
import { poseGlyph, statusIcon } from "./upload-view";
import { bigEnough, CAMERA, grab, lightOk, TARGET } from "./webcam";

export const SHOTS = REQUIRED_SLOTS as readonly PhotoSlot[];
export type Shots = Partial<Record<PhotoSlot, File>>;
export interface Checks { light: boolean; center: boolean; angle: boolean; one: boolean; yaw: number | null }

/**
 * Where MediaPipe reads a well-turned head: it under-reads a real 45° turn as about 39° (analysis/pose.ts,
 * ml/src/noseme_ml/qc/settings.py), so a check "within 5° of 45" would ask for a 50–57° turn.
 */
export const MEASURED_TARGET: Record<PhotoSlot, number> = { front: 0, right45: -39, left45: 39, right90: -70, left90: 70 };

/** The draft's four checks for one preview frame; the measured yaw must be within 5° of the slot's measured target. */
export function captureChecks(a: Analysis | null, slot: PhotoSlot): Checks {
  if (!a || !("slot" in a)) return { light: false, center: false, angle: false, one: false, yaw: null };
  return { light: lightOk(a.brightness), center: bigEnough(a) && Math.abs((a.centerX ?? 0.5) - 0.5) <= 0.15,
    angle: Math.abs(a.angles.yaw - MEASURED_TARGET[slot]) <= 5, one: a.faceCount === 1, yaw: Math.round(Math.abs(a.angles.yaw)) };
}

/** The shutter fills white only when every check passes (it works either way). */
export const allPass = (c: Checks) => c.light && c.center && c.angle && c.one;

/** The shot after `i`, or null after the last one (then the upload screen opens). */
export const nextShot = (i: number) => (i + 1 < SHOTS.length ? i + 1 : null);

/** Draws the guide into `root`; `done` gets the kept shots (also on Vazgeç). Returns a cleanup that stops the camera. */
export function captureScreen(root: HTMLElement, done: (shots: Shots) => void, analyze = analyzePhoto): () => void {
  const shots: Shots = {};
  let i = 0, shot: File | null = null, checks = captureChecks(null, SHOTS[0]!), stopped = false, stream: MediaStream | null = null;
  let lastUrl = "", stillUrl = "";
  const video = h("video", { autoplay: true, muted: true, playsinline: true }) as HTMLVideoElement;
  const still = h("img", { alt: "", hidden: true }) as HTMLImageElement;
  const flash = h("span", { class: "flash" });
  const pose = h("span", {});
  const finder = h("div", { class: "finder", role: "img", "aria-label": t.capCamera }, video, still, pose, flash);
  const count = h("span", { class: "count", "aria-live": "polite" });
  const bars = h("span", { class: "shots", "aria-hidden": "true" });
  const guideText = h("p", { class: "guide", "aria-live": "polite" });
  const list = h("ul", { class: "checks" });
  const last = h("span", { class: "last", "aria-hidden": "true" });
  const file = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => {
    const f = file.files?.[0];
    file.value = "";
    if (f) review(f);
  } }) as HTMLInputElement;
  const shutter = h("button", { type: "button", class: "shutter", "aria-label": t.capShutter, onclick: () => void take() }, h("i"));
  const aim = h("div", { class: "bottom" }, file, h("button", { type: "button", class: "gallery", onclick: () => file.click() }, t.capGallery), shutter, last);
  const use = h("button", { type: "button", class: "btn btn-primary", onclick: () => keep() }, t.useShot);
  const choose = h("div", { class: "choose", hidden: true }, h("button", { type: "button", class: "btn", onclick: () => review(null) }, t.retake), use);
  root.replaceChildren(h("div", { class: "capture" }, h("div", { class: "cam" },
    h("div", { class: "top" }, h("button", { type: "button", class: "link", onclick: () => done(shots) }, t.cancel), count, bars),
    finder, guideText, list, aim, choose)));

  const stop = () => {
    stopped = true;
    stream?.getTracks().forEach((track) => track.stop());
    for (const url of [stillUrl, lastUrl]) if (url) URL.revokeObjectURL(url);
  };

  function render() {
    const slot = SHOTS[i]!, ready = allPass(checks);
    count.textContent = t.capShot(i + 1, SHOTS.length);
    bars.replaceChildren(...SHOTS.map((_, k) => h("span", { class: k < i ? "done" : k === i ? "now" : "" })));
    guideText.textContent = shot ? t.capViews[slot]! : t.capGuides[slot]!;
    finder.className = `finder${shot ? " review" : ready ? " ready" : ""}`;
    const glyph = poseGlyph(-TARGET[slot]); // the glyph's sign: positive shows the right cheek
    glyph.setAttribute("viewBox", "-80 -90 160 180");
    glyph.insertAdjacentHTML("afterbegin", '<ellipse class="frame" cx="0" cy="0" rx="63" ry="76"/>');
    pose.replaceChildren(glyph);
    const rows: [boolean, string][] = [[checks.light, t.capLight], [checks.center, t.capCenter],
      [checks.angle, t.capAngle(checks.yaw === null ? "–" : String(checks.yaw), Math.abs(TARGET[slot]))], [checks.one, t.capOne]];
    list.replaceChildren(...rows.map(([ok, text]) => h("li", { class: ok ? "ok" : "" }, statusIcon(ok ? "ok" : "warning"), h("span", {}, text))));
    shutter.classList.toggle("ready", ready);
    last.replaceChildren(lastUrl ? h("img", { src: lastUrl, alt: "" }) : "");
    aim.hidden = !!shot; choose.hidden = !shot; video.hidden = !!shot; still.hidden = !shot;
  }

  // A shot from the camera or the file picker waits for Kullan; null goes back to aiming (Yeniden çek).
  function review(f: File | null) {
    if (stillUrl) URL.revokeObjectURL(stillUrl);
    stillUrl = f ? URL.createObjectURL(f) : "";
    if (f) still.src = stillUrl; else still.removeAttribute("src");
    shot = f;
    render();
    (f ? use : shutter).focus();
  }

  async function take() {
    if (video.readyState < 2) return;
    const image = await grab(video);
    if (!image || stopped) return;
    flash.classList.remove("go");
    void flash.offsetWidth; // restart the flash
    flash.classList.add("go");
    review(new File([image], `${SHOTS[i]}-camera.jpg`, { type: "image/jpeg" }));
  }

  function keep() {
    shots[SHOTS[i]!] = shot!;
    const next = nextShot(i);
    if (next === null) return done(shots);
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(shot!);
    i = next;
    checks = captureChecks(null, SHOTS[i]!);
    review(null);
  }

  async function watch() {
    while (!stopped) {
      const slot = SHOTS[i]!;
      if (!shot && video.readyState >= 2) {
        const image = await grab(video);
        const reading = image ? await analyze(image) : null;
        if (!stopped && !shot && slot === SHOTS[i]) { checks = captureChecks(reading, slot); render(); }
      }
      await new Promise((ok) => setTimeout(ok, 300));
    }
  }

  render();
  navigator.mediaDevices.getUserMedia(CAMERA)
    .then((s) => {
      stream = s;
      if (stopped) return stop();
      video.srcObject = s;
      void watch();
    })
    .catch(() => { if (!stopped) done(shots); }); // camera refused: straight to upload, as without a camera
  return stop;
}
