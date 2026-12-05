// Capture guide (web/design/drafts/capture.html, #139): the one dark screen. The three required shots one after
// another, with the pose outline, the on-device checks of webcam.ts and a shutter that always works. Shown only
// where the browser gives a camera (DECISIONS row 20); frames are measured in this tab and never leave it. The
// kept shots go to the upload screen, which uploads them as if they were picked there.
import { analyzePhoto, type Analysis } from "./analysis/analyze";
import type { PhotoSlot } from "./analysis/pose";
import { autoStep, HOLD_RING, IDLE, reading, rearm } from "./autoshot";
import { h } from "./dom";
import { playShutter, playTick, unlockSound } from "./shutter";
import { slotText, t } from "./strings";
import { REQUIRED_SLOTS } from "./types";
import { poseGlyph, statusIcon } from "./upload-view";
import { bigEnough, CAMERA, grab, lightOk, requestCamera, sharpEnough, TARGET } from "./webcam";

export const SHOTS = REQUIRED_SLOTS as readonly PhotoSlot[];
export type Shots = Partial<Record<PhotoSlot, File>>;
export interface Checks { light: boolean; center: boolean; angle: boolean; one: boolean; yaw: number | null }

/** MediaPipe reads a real 45° turn as about 39° (analysis/pose.ts), so the check aims at what it reads. */
const MEASURED_TARGET: Record<PhotoSlot, number> = { front: 0, right45: -39, left45: 39, right90: -70, left90: 70 };

/** The draft's four checks for one preview frame; the measured yaw must be within 5° of the slot's measured target. */
export function captureChecks(a: Analysis | null, slot: PhotoSlot): Checks {
  if (!a || !("slot" in a)) return { light: false, center: false, angle: false, one: false, yaw: null };
  return { light: lightOk(a.brightness), center: bigEnough(a) && Math.abs(a.centerX - 0.5) <= 0.15,
    angle: Math.abs(a.angles.yaw - MEASURED_TARGET[slot]) <= 5, one: a.faceCount === 1, yaw: Math.round(Math.abs(a.angles.yaw)) };
}

/** The shutter fills white only when every check passes (it works either way). */
export const allPass = (c: Checks) => c.light && c.center && c.angle && c.one;

/** The finder, shutter and line for one reading: ready only when every row passes and the frame is sharp, since the
 * automatic shot needs both (row 23). Every row passing on a blurred frame says so; otherwise the slot's guidance. */
export function aimState(c: Checks, sharp: boolean, slot: PhotoSlot): { ready: boolean; line: string } {
  const rows = allPass(c);
  return { ready: rows && sharp, line: rows && !sharp ? t.camSteady : t.capGuides[slot]! };
}

/** The shot after `i` of `total`, or null after the last one (then the upload screen opens). */
export const nextShot = (i: number, total = SHOTS.length) => (i + 1 < total ? i + 1 : null);

/** The shots to take: the three required ones, or one slot from upload's Çek on a phone (design #336). */
export const shotList = (only?: PhotoSlot): readonly PhotoSlot[] => (only ? [only] : SHOTS);

/** A slot's Çek opens the guide on a phone (design #336); a desktop keeps the camera sheet. */
export const slotUsesGuide = (coarse: boolean) => coarse;

/** What upload does once a slot's guide closes: upload the kept shot, show the refusal at the top, or give focus back
 * to the slot's Çek (Vazgeç, Esc). */
export type GuideEnd = { kind: "keep"; file: File } | { kind: "notice"; text: string } | { kind: "back" };
export function guideEnd(shots: Shots, slot: PhotoSlot, notice?: string): GuideEnd {
  const file = shots[slot];
  return file ? { kind: "keep", file } : notice ? { kind: "notice", text: notice } : { kind: "back" };
}

/** The top line: "1 / 3" through the three, or the slot's name for a single one. */
export const shotCount = (only: PhotoSlot | undefined, i: number) => (only ? slotText[only].label : t.capShot(i + 1, SHOTS.length));

/**
 * Draws the guide into `root`; `done` gets the kept shots (also on Vazgeç), and a notice when the camera is refused.
 * `only` takes that one slot (design #336: a slot's Çek on a phone), named at the top instead of "1 / 3".
 * Returns a cleanup that stops the camera.
 */
export function captureScreen(root: HTMLElement, done: (shots: Shots, notice?: string) => void, analyze = analyzePhoto,
  only?: PhotoSlot): () => void {
  const slots = shotList(only);
  unlockSound(); // runs inside the tap on Başla, so iOS lets the shutter sound play later
  const shots: Shots = {};
  let auto = IDLE, holding = false;
  let i = 0, shot: File | null = null, checks = captureChecks(null, slots[0]!), sharp = false, stopped = false, stream: MediaStream | null = null;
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
  const shutter = h("button", { type: "button", class: "shutter", "aria-label": t.capShutter, onclick: () => { unlockSound(); void take(); } }, h("i"));
  shutter.insertAdjacentHTML("beforeend", HOLD_RING);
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
    const slot = slots[i]!, { ready, line } = aimState(checks, sharp, slot);
    count.textContent = shotCount(only, i);
    if (!only) bars.replaceChildren(...slots.map((_, k) => h("span", { class: k < i ? "done" : k === i ? "now" : "" })));
    guideText.textContent = shot ? (only ? slotText[only].label : t.capViews[slot]!) : holding ? t.camHold : line;
    finder.className = `finder${shot ? " review" : ready ? " ready" : ""}`;
    const glyph = poseGlyph(-TARGET[slot]); // the glyph's sign: positive shows the right cheek
    glyph.setAttribute("viewBox", "-80 -90 160 180");
    glyph.insertAdjacentHTML("afterbegin", '<ellipse class="frame" cx="0" cy="0" rx="63" ry="76"/>');
    pose.replaceChildren(glyph);
    const rows: [boolean, string][] = [[checks.light, t.capLight], [checks.center, t.capCenter],
      [checks.angle, t.capAngle(checks.yaw === null ? "–" : String(checks.yaw), Math.abs(TARGET[slot]))], [checks.one, t.capOne]];
    list.replaceChildren(...rows.map(([ok, text]) => h("li", { class: ok ? "ok" : "" }, statusIcon(ok ? "ok" : "warning"), h("span", {}, text))));
    shutter.classList.toggle("ready", ready);
    shutter.classList.toggle("holding", holding && !shot);
    last.replaceChildren(lastUrl ? h("img", { src: lastUrl, alt: "" }) : "");
    aim.hidden = !!shot; choose.hidden = !shot; video.hidden = !!shot; still.hidden = !shot;
  }

  // A shot from the camera or the file picker waits for Kullan; null goes back to aiming (Yeniden çek).
  function review(f: File | null) {
    if (stillUrl) URL.revokeObjectURL(stillUrl);
    stillUrl = f ? URL.createObjectURL(f) : "";
    if (f) still.src = stillUrl; else still.removeAttribute("src");
    shot = f;
    auto = rearm(performance.now()); // a new aim never shoots at once
    holding = false;
    render();
    (f ? use : shutter).focus();
  }

  // `ready` is the frame that just passed the automatic hold. Every shot, automatic or not, waits for Kullan (row 23).
  async function take(ready?: Blob) {
    if (video.readyState < 2) return;
    const image = ready ?? await grab(video);
    if (!image || stopped || shot) return; // a gallery pick may have come first
    flash.classList.remove("go");
    void flash.offsetWidth; // restart the flash
    flash.classList.add("go");
    playShutter();
    review(new File([image], `${slots[i]}-camera.jpg`, { type: "image/jpeg" }));
  }

  function keep() {
    shots[slots[i]!] = shot!;
    const next = nextShot(i, slots.length);
    if (next === null) return done(shots);
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(shot!);
    i = next;
    checks = captureChecks(null, slots[i]!);
    sharp = false;
    review(null);
  }

  async function watch() {
    while (!stopped) {
      const slot = slots[i]!;
      if (!shot && video.readyState >= 2) {
        const image = await grab(video);
        const a = image ? await analyze(image) : null;
        if (!stopped && !shot && slot === slots[i]) {
          checks = captureChecks(a, slot);
          sharp = !!a && "slot" in a && sharpEnough(a); // not on the draft's list, but row 23 asks for it
          const step = autoStep(auto, reading(a, aimState(checks, sharp, slot).ready), performance.now());
          if (step.act.kind === "hold" && step.act.since !== auto.holdSince) { // a new hold, or one restarted
            playTick();
            shutter.classList.remove("holding");
            void shutter.offsetWidth; // restart the ring
          }
          auto = step.state;
          holding = step.act.kind === "hold";
          render();
          if (step.act.kind === "shoot") await take(image ?? undefined);
        }
      }
      await new Promise((ok) => setTimeout(ok, holding ? 100 : 300)); // read faster while a hold runs
    }
  }

  render();
  requestCamera(CAMERA)
    .then((s) => {
      stream = s;
      if (stopped) return stop();
      video.srcObject = s;
      void watch();
    })
    .catch(() => { if (!stopped) done(shots, t.camDenied); }); // camera refused: straight to upload, saying why
  return stop;
}
