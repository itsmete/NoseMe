// The camera in place on the upload screen (web/design/drafts/upload.html, MC 6 Dec): "Kamerayı aç" turns the step
// card's picture into the finder, and a tile's "Fotoğraf çek" opens the same finder in a small sheet. The ring, the
// checks, the hints and the automatic 1.5 s hold are the capture guide's own (capture.ts, autoshot.ts, webcam.ts);
// frames are read in this tab and never leave it. Every shot waits for Kullan (row 23). The phone route /cek keeps
// the full-screen guide.
import "./dialog-scrim.css"; // its own file: also on the drafted screens, where style.css is off
import type { Analysis } from "./analysis/analyze";
import { type Aim, aimState, advice, captureChecks, type Checks, fullProfile, isProfile, recentBest, ringSvg, sharpOk, towardSide, turnCue } from "./capture";
import { autoStep, IDLE, reading, rearm } from "./autoshot";
import { onScrim, closeMs } from "./confirm";
import { h } from "./dom";
import { playShutter, playTick } from "./shutter";
import { slotText, t } from "./strings";
import { CAMERA, freeze, jpeg, largest, reading as readFrame, requestCamera } from "./webcam";

type Analyze = (image: Blob) => Promise<Analysis | null>;
const read = (a: Analysis | null) => !!a && "slot" in a;

// The draft's line icons for the camera's buttons: the shutter, the tick, the camera and the open folder.
const ICONS: Record<string, [string, string]> = {
  shoot: ["0 0 18 18", '<circle cx="9" cy="9" r="7" fill="none" stroke="currentColor" stroke-width="1.7"/><circle cx="9" cy="9" r="4" fill="currentColor"/>'],
  use: ["0 0 16 16", '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'],
  retake: ["0 0 16 16", '<g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M2 5.5h2.6L6 3.5h4l1.4 2H14v7H2z"/><circle cx="8" cy="9" r="2.3"/></g>'],
  file: ["0 0 16 16", '<g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="M2 12.6V3.4h4l1.5 1.6h5.1v2"/><path d="M2 12.6l2.2-5.6h10.2l-2.2 5.6z"/></g>'],
};
type Kind = "shoot" | "file" | "off" | "cancel" | "use" | "retake";

/** One of the camera's buttons as the draft draws it: Çek and Kullan dark, Kamerayı kapat a link, the rest light. */
export function camButton(kind: Kind, act: () => void, attrs: Record<string, string | boolean> = {}): HTMLElement {
  const text = { shoot: t.capShutter, use: t.useShot, retake: t.retake, cancel: t.cancel, file: t.guided.fromFolder, off: t.guided.camOff }[kind];
  const cls = kind === "off" ? "link" : kind === "shoot" || kind === "use" ? "btn btn-primary" : "btn";
  const el = h("button", { type: "button", class: cls, "data-key": `cam:${kind}`, onclick: act, ...attrs }, text);
  const icon = ICONS[kind];
  if (icon) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", icon[0]);
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = icon[1]; // fixed markup from this file
    el.prepend(svg);
  }
  return el;
}

/** The automatic shot: a front or 45° view once every check passes on a sharp frame. A profile (rarely read, #342) and
 *  an extra (any angle, MC 6 Dec) are taken with Çek only. */
export const autoReady = (c: Checks, sharp: boolean, aim: Aim) => aim !== "extra" && aimState(c, sharp, aim).ready;

/** The ring's turn cue: none on a shot under review or a reached profile, else the guide's own. */
export function ringCue(a: Analysis | null, aim: Aim, turned: number, shot: boolean): { at: number; half: number } {
  return shot || fullProfile(a, aim, turned) ? { at: 0, half: 0 } : turnCue(a, aim);
}

/** The finder's state class: a shot under review, every tick lit when the photo can be taken, the sweep during the hold. */
export function finderClass(o: { shot: boolean; ready: boolean; holding: boolean }): string {
  return o.shot ? "review" : [o.ready ? "ready" : "", o.holding ? "sweep" : ""].filter(Boolean).join(" ");
}

/** The live hint under the card's lead: Böyle kalın during the hold, else the one thing to do next. The slot's own
 *  guide line is the lead above, so it is not said twice. */
export function liveHint(o: { shot: boolean; holding: boolean; aim: Aim; seen: Analysis | null; turned: number; checks: Checks; sharp: boolean }): string {
  if (o.shot) return "";
  if (o.holding) return t.camHold;
  if (!read(o.seen)) return !isProfile(o.aim) ? t.camNoFace : fullProfile(o.seen, o.aim, o.turned) ? t.tipFullProfile : t.camProfile;
  const tip = advice(o.seen, o.aim, o.turned);
  if (tip) return tip;
  return aimState(o.checks, o.sharp, o.aim).line === t.camSteady ? t.camSteady : "";
}

/** The buttons under a live finder: in the card Çek, Klasörden seç and Kamerayı kapat, in the sheet Vazgeç, Klasörden seç
 *  and Çek (none without a camera); with a shot under review, Kullan and Yeniden çek. */
export function liveButtons(where: "card" | "sheet", shot: boolean, camera: boolean): Kind[] {
  if (shot) return where === "card" ? ["use", "retake"] : ["retake", "use"];
  return where === "card" ? ["shoot", "file", "off"] : ["cancel", "file", ...(camera ? ["shoot" as const] : [])];
}

export interface CardCamera {
  /** The finder (video, the shot, ring, flash) and the hint line: one of each, moved into the card or sheet on each draw. */
  finder: HTMLElement;
  hint: HTMLElement;
  readonly shot: File | null;
  readonly denied: boolean;
  /** What the readings aim at; null pauses them (the card shows something else). */
  aim(next: Aim | null): void;
  shoot(): void;
  retake(): void;
  /** The shot to keep; the camera goes back to aiming. */
  use(): File | null;
  /** Plays the preview again: moving a <video> into a new tree pauses it (main-rev1 on #473), and a paused preview
   *  would freeze the finder and hand Çek an old frame. Called after every draw that moves the finder. */
  resume(): void;
  stop(): void;
}

/** Opens the camera. `changed` is called when a shot is taken or dropped, or the camera is refused. */
export function cardCamera(analyze: Analyze, changed: () => void): CardCamera {
  const video = h("video", { autoplay: true, muted: true, playsinline: true, "aria-label": t.capCamera }) as HTMLVideoElement;
  const still = h("img", { class: "still", alt: "", hidden: true }) as HTMLImageElement;
  const flash = h("span", { class: "flash" });
  const ring = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  ring.setAttribute("class", "ring");
  ring.setAttribute("aria-hidden", "true");
  const finder = h("div", { class: "g-finder" }, video, still, ring, flash);
  const hint = h("p", { class: "g-hint", "aria-live": "polite" });
  let target: Aim | null = null, shot: File | null = null, stillUrl = "", denied = false, stopped = false, stream: MediaStream | null = null;
  let auto = IDLE, holding = false, seen: Analysis | null = null, turned = 0, sharp = false, checks = captureChecks(null, "front"), drawn = "";
  let recent: { at: number; s: number }[] = [];

  function drawRing() {
    const { width, height } = finder.getBoundingClientRect();
    if (!width || !height || !target) return;
    const svg = ringSvg(width, height, ringCue(seen, target, turned, !!shot));
    if (svg === drawn) return; // a redraw would restart the sweep and the breathing
    drawn = svg;
    ring.setAttribute("viewBox", `0 0 ${width} ${height}`);
    ring.innerHTML = svg;
  }
  const sized = new ResizeObserver(() => drawRing());
  sized.observe(finder);

  function show() {
    const ready = !!target && (autoReady(checks, sharp, target) || fullProfile(seen, target, turned) || (target === "extra" && read(seen)));
    finder.className = ["g-finder", finderClass({ shot: !!shot, ready, holding })].filter(Boolean).join(" ");
    const say = target ? liveHint({ shot: !!shot, holding, aim: target, seen, turned, checks, sharp }) : "";
    if (hint.textContent !== say) hint.textContent = say; // read out only when it changes
    drawRing();
  }

  // A new aim, a retake or a kept shot: nothing read yet, and no hold for a moment, so one pose is never taken twice.
  function fresh() {
    auto = rearm(performance.now());
    holding = false;
    seen = null;
    turned = 0;
    sharp = false;
    recent = [];
    if (target) checks = captureChecks(null, target);
  }

  function review(f: File | null, image?: Blob) {
    shot = f;
    if (stillUrl) URL.revokeObjectURL(stillUrl);
    stillUrl = image ? URL.createObjectURL(image) : "";
    if (stillUrl) still.src = stillUrl;
    still.hidden = !f;
    if (!f) fresh();
    show();
    changed();
  }

  // `ready` is the frame that just passed the automatic hold; Çek freezes the preview as it is now.
  async function take(ready?: HTMLCanvasElement) {
    if (!target || shot || video.readyState < 2) return;
    const aim = target, image = await jpeg(ready ?? freeze(video)); // the shot is full size
    if (!image || stopped || shot || aim !== target) return;
    flash.classList.remove("go");
    void flash.offsetWidth; // restart the flash
    flash.classList.add("go");
    playShutter();
    review(new File([image], `${aim}-camera.jpg`, { type: "image/jpeg" }), image);
  }

  async function watch() {
    while (!stopped) {
      const aim = target;
      if (aim && !shot && video.readyState >= 2 && finder.isConnected) {
        const frame = freeze(video);
        const a = await readFrame(frame, analyze);
        if (!stopped && !shot && aim === target) {
          checks = captureChecks(a, aim);
          seen = a;
          if (a && "slot" in a && aim !== "extra") turned = towardSide(a.angles.yaw, aim);
          sharp = !!a && "slot" in a && sharpOk(a.sharpness, recentBest(recent, performance.now(), a.sharpness)); // row 23
          const step = autoStep(auto, reading(a, autoReady(checks, sharp, aim)), performance.now());
          if (step.act.kind === "hold" && step.act.since !== auto.holdSince) { // a new hold, or one restarted
            playTick();
            finder.classList.remove("sweep");
            void finder.offsetWidth; // restart the sweep
          }
          auto = step.state;
          holding = step.act.kind === "hold";
          show();
          if (step.act.kind === "shoot") await take(frame);
        }
      }
      await new Promise((ok) => setTimeout(ok, holding ? 100 : 300)); // read faster while a hold runs
    }
  }

  requestCamera(CAMERA).then((s) => {
    stream = s;
    if (stopped) return s.getTracks().forEach((track) => track.stop());
    video.srcObject = s;
    void largest(s).finally(() => { if (!stopped) void watch(); });
  }, () => {
    if (stopped) return;
    denied = true;
    changed();
  });

  return {
    finder, hint,
    get shot() { return shot; },
    get denied() { return denied; },
    aim(next) {
      if (next === target) return;
      target = next;
      drawn = "";
      fresh();
      show();
    },
    shoot: () => void take(),
    retake: () => review(null),
    resume() {
      if (!stopped && stream && video.paused) void video.play().catch(() => {});
    },
    use() {
      const f = shot;
      review(null);
      return f;
    },
    stop() {
      stopped = true;
      sized.disconnect();
      stream?.getTracks().forEach((track) => track.stop());
      if (stillUrl) URL.revokeObjectURL(stillUrl);
    },
  };
}

export interface SheetOn {
  /** Kullan: the shot for this slot or extra. */
  use(file: File): void;
  /** Klasörden seç: the slot's own file picker (the sheet closes first). */
  file(): void;
  /** The sheet has gone, by any way out. */
  closed(): void;
}

/**
 * "Fotoğraf çek" from a tile (drafts/upload.html openCamSheet): the same finder in a small sheet, for any photo slot or
 * an extra. Kullan fills it and closes the sheet; Vazgeç, Esc or the scrim close it with nothing. Closing stops the camera.
 */
export function cameraSheet(aim: Aim, analyze: Analyze, on: SheetOn): { close(): void } {
  const foot = h("div", { class: "foot" });
  const cam = cardCamera(analyze, () => draw());
  const name = aim === "extra" ? t.extras.add : slotText[aim].label;
  const dialog = h("dialog", { class: "scrim pick camera", "aria-labelledby": "cs-title" },
    h("div", { class: "sheet" },
      h("div", { class: "head" }, h("h2", { class: "h2", id: "cs-title" }, name), h("p", { class: "small muted" }, t.capGuides[aim] ?? "")),
      h("div", { class: "g-pose cam cs-finder" }, cam.finder), cam.hint, foot)) as HTMLDialogElement;
  let gone = false;
  // `at once` leaves no fade: the page behind must take the click on its file picker straight away.
  const close = (atOnce = false) => {
    if (gone) return;
    gone = true;
    cam.stop();
    dialog.classList.add("out"); // sinks and fades, then goes
    const end = () => { // once it is gone, so focus can go back to the page
      dialog.close();
      dialog.remove();
      on.closed();
    };
    if (atOnce) end();
    else setTimeout(end, closeMs(matchMedia("(prefers-reduced-motion: reduce)").matches));
  };
  const acts: Record<Kind, () => void> = {
    shoot: () => cam.shoot(), retake: () => cam.retake(), cancel: () => close(), off: () => close(),
    use: () => { const f = cam.use(); close(); if (f) on.use(f); },
    file: () => { close(true); on.file(); },
  };
  function draw() {
    if (cam.denied) cam.hint.textContent = t.guided.camDenied;
    foot.replaceChildren(...liveButtons("sheet", !!cam.shot, !cam.denied).map((kind) => camButton(kind, acts[kind])));
    foot.querySelector<HTMLElement>(".btn-primary, [data-key='cam:cancel']")?.focus();
  }
  dialog.addEventListener("click", (e) => { if (onScrim(e.target, dialog)) close(); });
  dialog.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  document.body.append(dialog);
  dialog.showModal();
  cam.aim(aim);
  draw();
  return { close };
}
