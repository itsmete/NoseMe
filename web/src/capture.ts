// Capture guide (web/design/drafts/capture.html, #139, #342): the one dark screen. The three required shots one after
// another, then both profiles, suggested and skippable (DECISIONS row 35), or one slot or extra, with the Face ID style
// finder, the on-device checks of webcam.ts and a shutter that always works. Shown only where the browser gives a
// camera (DECISIONS row 20); frames are measured in this tab and never leave it. The kept shots go to the upload
// screen, which uploads them as if they were picked there.
import { analyzePhoto, type Analysis } from "./analysis/analyze";
import { MEASURED_YAW, otherSide, shownDegrees, type PhotoSlot } from "./analysis/pose";
import { autoStep, IDLE, reading, rearm } from "./autoshot";
import { h } from "./dom";
import { heicPreview, isHeic } from "./heic";
import { playShutter, playTick, unlockSound } from "./shutter";
import { slotText, t } from "./strings";
import { REQUIRED_SLOTS } from "./types";
import { poseSilhouette, statusIcon } from "./upload-view";
import { bigEnough, CAMERA, freeze, jpeg, largest, lightOk, MIN_SHARPNESS, reading as readFrame, requestCamera, TARGET } from "./webcam";

/** The two profiles after the required three: the nose's own outline, asked for strongly but never required (row 35). */
export const PROFILES = ["right90", "left90"] as const satisfies readonly PhotoSlot[];
/** The guide's shots without a slot: the three required ones, then both profiles. */
export const SHOTS: readonly PhotoSlot[] = [...(REQUIRED_SLOTS as readonly PhotoSlot[]), ...PROFILES];
/** A shot the guide may skip (Atla): a profile in the full run; a single slot from upload is never skipped, only Vazgeç. */
export const skippable = (aim: Aim, only?: Aim) => !only && isProfile(aim);
/** The yaw the silhouette uses for a profile, as on upload's profile tiles: the nose to the right for the right profile. */
const SIL_YAW: Record<(typeof PROFILES)[number], number> = { right90: 90, left90: -90 };

/** The line upload shows on top when the full run ends with the required three but without a profile (row 35);
 * null when a profile is in, the run was a single slot, or a required shot is still missing (upload shows that). */
export function missingProfiles(shots: Shots, only?: Aim): string | null {
  if (only || !REQUIRED_SLOTS.every((s) => shots[s as PhotoSlot])) return null;
  const missing = PROFILES.filter((p) => !shots[p]);
  return missing.length ? t.capNoProfile(missing.length === 1 ? slotText[missing[0]!].label : null) : null;
}
/** What the guide aims at: a photo slot, or an extra photo from any angle (row 25). */
export type Aim = PhotoSlot | "extra";
export type Shots = Partial<Record<Aim, File>>;
/** A full profile: MediaPipe rarely reads it, so there is no automatic hold and the angle row is said, not checked. */
export const isProfile = (aim: Aim) => aim === "right90" || aim === "left90";
export interface Checks { light: boolean; center: boolean; angle: boolean; one: boolean; yaw: number | null; otherSide?: boolean }

/** MediaPipe reads a real 45° turn as about 39° (analysis/pose.ts), so the check aims at what it reads. */
const MEASURED_TARGET = MEASURED_YAW;

/** The draft's four checks for one preview frame; the measured yaw must be within 5° of the slot's measured target.
 * An extra takes any angle once a face is read. */
export function captureChecks(a: Analysis | null, aim: Aim): Checks {
  if (!a || !("slot" in a)) return { light: false, center: false, angle: false, one: false, yaw: null };
  return { light: lightOk(a.brightness), center: bigEnough(a) && Math.abs(a.centerX - 0.5) <= 0.15,
    angle: aim === "extra" || Math.abs(a.angles.yaw - MEASURED_TARGET[aim]) <= 5, one: a.faceCount === 1,
    yaw: aim === "extra" ? Math.round(Math.abs(a.angles.yaw)) : shownDegrees(a.angles.yaw, aim),
    ...(aim !== "extra" && otherSide(a.angles.yaw, aim) ? { otherSide: true } : {}) };
}

/**
 * The turn cue on the ring: where to turn, as a clock angle on screen (0 top, 90 right, 270 left), and the arc's half
 * width in degrees. The preview is a mirror, so "sola çevirin" lights the left. The arc narrows as the angle closes in
 * and is gone once it passes; an extra or a face not read has none, except on a profile.
 */
export function turnCue(a: Analysis | null, aim: Aim): { at: number; half: number } {
  const read = !!a && "slot" in a;
  // A profile keeps its arc on the turn side (#808): full while the face is not read, as MediaPipe often loses it.
  if (isProfile(aim) && !read) return { at: MEASURED_TARGET[aim] < 0 ? 270 : 90, half: 45 };
  if (aim === "extra" || !read) return { at: 0, half: 0 };
  const delta = a.angles.yaw - MEASURED_TARGET[aim]; // above the target: turn left (webcam.ts guide)
  return Math.abs(delta) <= 5 ? { at: 0, half: 0 } : { at: delta > 0 ? 270 : 90, half: Math.min(45, Math.abs(delta) * 2.5) };
}

/** The finder's overlay in its own pixels (w × h): the outside dimmed round an oval (4:5, about 62 % of the width)
 * and a ring of 60 ticks, those within the cue's arc lit. Each tick carries its index for the clockwise sweep. */
export function ringSvg(w: number, h: number, cue: { at: number; half: number }): string {
  let a = w * 0.31, b = a * 1.25;
  if (b > h * 0.4) { b = h * 0.4; a = b / 1.25; }
  const cx = w / 2, cy = h * 0.46, A = a + 6, B = b + 6, f = (n: number) => n.toFixed(1);
  let s = `<path class="dim" fill-rule="evenodd" d="M0 0H${f(w)}V${f(h)}H0Z M${f(cx - a)} ${f(cy)} a${f(a)} ${f(b)} 0 1 0 ${f(2 * a)} 0 a${f(a)} ${f(b)} 0 1 0 ${f(-2 * a)} 0Z"/>`;
  for (let i = 0; i < 60; i++) {
    const deg = i * 6, r = (deg * Math.PI) / 180, sx = Math.sin(r), sy = Math.cos(r), px = cx + A * sx, py = cy - B * sy;
    let nx = sx / A, ny = -sy / B;
    const l = Math.hypot(nx, ny);
    nx /= l; ny /= l;
    const off = Math.min(Math.abs(deg - cue.at), 360 - Math.abs(deg - cue.at));
    s += `<line class="tk${cue.half && off <= cue.half ? " cue" : ""}" style="--i:${i}" x1="${f(px + nx * 2)}" y1="${f(py + ny * 2)}" x2="${f(px + nx * 12)}" y2="${f(py + ny * 12)}"/>`;
  }
  return s;
}

/** The shutter fills white only when every check passes (it works either way). */
export const allPass = (c: Checks) => c.light && c.center && c.angle && c.one;

/** The finder, shutter and line for one reading: ready only when every row passes and the frame is sharp, since the
 * automatic shot needs both (row 23). Every row passing on a blurred frame says so; otherwise the slot's guidance. */
export function aimState(c: Checks, sharp: boolean, aim: Aim): { ready: boolean; line: string } {
  const rows = allPass(c) && !isProfile(aim); // a profile has no automatic hold (#342)
  return { ready: rows && sharp, line: rows && !sharp ? t.camSteady : t.capGuides[aim]! };
}

/**
 * Sharp enough for the automatic shot (row 23): the server's limit, or, on a camera that is soft by itself (a laptop
 * webcam reads about 6 when perfectly still), 80 % of the best this camera gave in the last 2 s. Only recent frames
 * count, because sharpness changes with the pose (a front view reads higher than a 45° turn). Motion blur still drops
 * below that; the camera's own softness no longer blocks the shot. A floor of 5 keeps a steadily blurry camera from
 * ever shooting by itself (row 23, main #903). The server's QC stays the judge of the photo.
 */
export const sharpOk = (sharpness: number, best: number) => sharpness >= Math.max(5, Math.min(MIN_SHARPNESS, 0.8 * best));

/** The best sharpness of the readings in the last `ms`, keeping only those in `recent` (oldest first). */
export function recentBest(recent: { at: number; s: number }[], now: number, s: number, ms = 2000): number {
  recent.push({ at: now, s });
  while (recent.length && recent[0]!.at < now - ms) recent.shift();
  return Math.max(...recent.map((r) => r.s));
}

/** The shot after `i` of `total`, or null after the last one (then the upload screen opens). */
export const nextShot = (i: number, total = SHOTS.length) => (i + 1 < total ? i + 1 : null);

/** The shots to take: the three required ones and both profiles, or one slot or extra from upload's Çek (designs #336, #342). */
export const shotList = (only?: Aim): readonly Aim[] => (only ? [only] : SHOTS);

/** What upload does once a slot's guide closes: upload the kept shot, show the refusal at the top, or give focus back
 * to the slot's Çek (Vazgeç, Esc). */
export type GuideEnd = { kind: "keep"; file: File } | { kind: "notice"; text: string } | { kind: "back" };
export function guideEnd(shots: Shots, aim: Aim, notice?: string): GuideEnd {
  const file = shots[aim];
  return file ? { kind: "keep", file } : notice ? { kind: "notice", text: notice } : { kind: "back" };
}

/** The name of one slot or of an extra. */
export const aimName = (aim: Aim) => (aim === "extra" ? t.extras.asExtra : slotText[aim].label);

/** The top line: "1 / 5" through the run, "4 / 5 · Önerilir" on a profile, or the name for a single one. */
export const shotCount = (only: Aim | undefined, i: number) => (only ? aimName(only)
  : `${t.capShot(i + 1, SHOTS.length)}${isProfile(SHOTS[i]!) ? ` · ${t.capSuggested}` : ""}`);

// MediaPipe reads a full profile as about 70, and usually loses the face on the way there.
const PROFILE_READ = 62, PROFILE_LOST = 45;
/** How far the head is turned to the slot's side, as MediaPipe reads it; below zero on the other side. */
export const towardSide = (yaw: number, aim: PhotoSlot) => yaw * Math.sign(MEASURED_TARGET[aim]);

/** A profile counts as reached when read far enough round, or lost while already well turned (`turned`: towardSide of
 * the last face read for this shot). It ticks the row; the shot stays the person's (no automatic hold, #342). */
export function fullProfile(a: Analysis | null, aim: Aim, turned: number): boolean {
  if (aim === "extra" || !isProfile(aim)) return false;
  return a && "slot" in a ? towardSide(a.angles.yaw, aim) >= PROFILE_READ : turned >= PROFILE_LOST;
}

/** The one thing to do next, from the last reading, or null when the guide's own line fits (no face yet, all well). */
export function advice(a: Analysis | null, aim: Aim, turned: number): string | null {
  if (!a || !("slot" in a)) return fullProfile(a, aim, turned) ? t.tipFullProfile : null;
  if (a.faceCount > 1) return t.tipOne;
  if (!lightOk(a.brightness)) return a.brightness < 0.5 ? t.tipDark : t.tipBright;
  if (!bigEnough(a)) return t.tipCloser;
  // The preview is a mirror: a face left of the middle in the frame shows on the right of the screen.
  if (Math.abs(a.centerX - 0.5) > 0.15) return t.tipMove(a.centerX < 0.5 ? "sola" : "sağa");
  if (aim === "extra") return null;
  const target = MEASURED_TARGET[aim], side = target < 0 ? "sola" : "sağa";
  if (target && towardSide(a.angles.yaw, aim) < -10) return t.tipOtherSide(side);
  if (isProfile(aim)) return fullProfile(a, aim, turned) ? t.tipFullProfile : t.tipTurn(side);
  const delta = a.angles.yaw - target; // above the target: turn left, as the ring cue says
  return Math.abs(delta) > 5 ? t.tipTurn(delta > 0 ? "sola" : "sağa") : null;
}

/** The check rows: a profile says its angle (info, never a warning), drops one-face and shows light and centre only
 * once a face is found (#735); an extra takes any angle. */
export function checkRows(c: Checks, aim: Aim, full = false): { state: "ok" | "warning" | "info"; text: string }[] {
  const row = (ok: boolean, text: string) => ({ state: ok ? "ok" as const : "warning" as const, text });
  const light = row(c.light, t.capLight), center = row(c.center, t.capCenter), profile = { state: full ? "ok" as const : "info" as const, text: t.capFullProfile };
  if (isProfile(aim)) return c.yaw === null ? [profile] : [light, center, profile];
  const angle = aim === "extra" ? t.capAnyAngle : c.otherSide ? t.capOtherSide(Math.abs(TARGET[aim])) : t.capAngle(c.yaw === null ? "–" : String(c.yaw), Math.abs(TARGET[aim]));
  return [light, center, row(c.angle, angle), row(c.one, t.capOne)];
}

/**
 * Draws the guide into `root`; `done` gets the kept shots (also on Vazgeç), and a notice when the camera is refused.
 * `only` takes that one slot or an extra (designs #336, #342: a Çek on upload), named at the top instead of "1 / 3".
 * Esc is Vazgeç. `gallery` replaces the guide's own file picker (#355: over upload, upload's picker for the slot).
 * Returns a cleanup that stops the camera.
 */
export function captureScreen(root: HTMLElement, done: (shots: Shots, notice?: string) => void, analyze = analyzePhoto,
  only?: Aim, gallery?: () => void): () => void {
  const slots = shotList(only);
  unlockSound(); // runs inside the tap on Başla, so iOS lets the shutter sound play later
  const shots: Shots = {};
  let auto = IDLE, holding = false;
  const recent: { at: number; s: number }[] = []; // sharpness of the last 2 s of readings
  let i = 0, shot: File | null = null, checks = captureChecks(null, slots[0]!), sharp = false, stopped = false, stream: MediaStream | null = null;
  let drawable: Blob | null = null; // the shot under review, as an <img> can draw it
  let lastUrl = "", stillUrl = "", seen: Analysis | null = null, drawn = "", turned = 0;
  const video = h("video", { autoplay: true, muted: true, playsinline: true }) as HTMLVideoElement;
  const still = h("img", { alt: "", hidden: true }) as HTMLImageElement;
  const flash = h("span", { class: "flash" });
  const ring = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  ring.setAttribute("class", "ring");
  ring.setAttribute("aria-hidden", "true");
  const finder = h("div", { class: "finder", role: "img", "aria-label": t.capCamera }, video, still, ring, flash);
  const count = h("span", { class: "count", "aria-live": "polite" });
  const bars = h("span", { class: "shots", "aria-hidden": "true" });
  const guideText = h("p", { class: "guide", "aria-live": "polite" });
  const list = h("ul", { class: "checks" });
  // On a profile: how to turn; in the full run also why it matters, beside the profile's silhouette (row 35).
  const sil = h("span", { class: "psil", "aria-hidden": "true" });
  const why = h("b", {}, t.capProfileWhy, " ");
  const note = h("p", { class: "pnote", hidden: true }, sil, h("span", {}, why, t.camProfile));
  const skip = h("button", { type: "button", class: "link skip", hidden: true, onclick: () => next() }, t.capSkip);
  let silFor = "";
  // Vazgeç, Esc and the end of the run: the kept shots go to upload, with a line when a profile was left out.
  const finish = () => done(shots, missingProfiles(shots, only) ?? undefined);
  const last = h("span", { class: "last", "aria-hidden": "true" });
  const file = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => {
    const f = file.files?.[0];
    file.value = "";
    if (f) review(f);
  } }) as HTMLInputElement;
  const shutter = h("button", { type: "button", class: "shutter", "aria-label": t.capShutter, onclick: () => { unlockSound(); void take(); } }, h("i"));
  const aim = h("div", { class: "bottom" }, file, h("button", { type: "button", class: "gallery", onclick: () => (gallery ? gallery() : file.click()) }, t.capGallery), shutter, last);
  const use = h("button", { type: "button", class: "btn btn-primary", onclick: () => keep() }, t.useShot);
  const choose = h("div", { class: "choose", hidden: true }, h("button", { type: "button", class: "btn", onclick: () => { turned = 0; review(null); } }, t.retake), use);
  root.replaceChildren(h("div", { class: "capture" }, h("div", { class: "cam" },
    h("div", { class: "top" }, h("button", { type: "button", class: "link", onclick: finish }, t.cancel), count, bars, skip),
    finder, guideText, list, note, aim, choose)));
  const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && !stopped) finish(); }; // desktop: Esc is Vazgeç
  document.addEventListener("keydown", onKey);
  const sized = new ResizeObserver(() => drawRing());
  sized.observe(finder);

  // The ring in the finder's own pixels, so the oval stays an oval at every size.
  function drawRing() {
    const { width, height } = finder.getBoundingClientRect();
    if (!width || !height) return;
    const svg = ringSvg(width, height, shot || fullProfile(seen, slots[i]!, turned) ? { at: 0, half: 0 } : turnCue(seen, slots[i]!));
    if (svg === drawn) return; // a redraw would restart the sweep and the breathing
    drawn = svg;
    ring.setAttribute("viewBox", `0 0 ${width} ${height}`);
    ring.innerHTML = svg;
  }

  const stop = () => {
    stopped = true;
    document.removeEventListener("keydown", onKey);
    sized.disconnect();
    stream?.getTracks().forEach((track) => track.stop());
    for (const url of [stillUrl, lastUrl]) if (url) URL.revokeObjectURL(url);
  };

  function render() {
    const slot = slots[i]!, { ready, line } = aimState(checks, sharp, slot), full = fullProfile(seen, slot, turned);
    count.textContent = shotCount(only, i);
    if (!only) bars.replaceChildren(...slots.map((_, k) => h("span", { class: k < i ? "done" : k === i ? "now" : "" })));
    const say = shot ? (only ? aimName(only) : t.capViews[slot]!) : holding ? t.camHold : advice(seen, slot, turned) ?? line;
    if (guideText.textContent !== say) guideText.textContent = say; // read out only when it changes
    // All checks passed: every tick goes white; during the 1.5 s hold a sweep fills them clockwise (#342).
    finder.className = `finder${shot ? " review" : ready || full ? " ready" : ""}${holding && !shot ? " sweep" : ""}`;
    drawRing();
    list.replaceChildren(...checkRows(checks, slot, full).map((r) => {
      const li = h("li", { class: r.state === "warning" ? "" : r.state }, h("span", {}, r.text));
      if (r.state === "info") li.insertAdjacentHTML("afterbegin", '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="2.5" fill="currentColor"/></svg>');
      else li.prepend(statusIcon(r.state));
      return li;
    }));
    note.hidden = !isProfile(slot) || !!shot;
    const suggest = skippable(slot, only) && slot !== "extra"; // the full run's profile: why, silhouette and Atla
    note.classList.toggle("why", suggest);
    why.hidden = sil.hidden = !suggest;
    if (suggest && silFor !== slot) { silFor = slot; sil.replaceChildren(poseSilhouette(SIL_YAW[slot as keyof typeof SIL_YAW], true)); }
    skip.hidden = !suggest || !!shot;
    bars.hidden = !skip.hidden; // one item in the top row's right cell
    shutter.classList.toggle("ready", ready || isProfile(slot)); // on a profile only the shutter takes it
    last.replaceChildren(lastUrl ? h("img", { src: lastUrl, alt: "" }) : "");
    aim.hidden = !!shot; choose.hidden = !shot; video.hidden = !!shot; still.hidden = !shot;
  }

  function draw(image: Blob | null) {
    drawable = image;
    if (stillUrl) URL.revokeObjectURL(stillUrl);
    stillUrl = image ? URL.createObjectURL(image) : "";
    if (image) still.src = stillUrl; else still.removeAttribute("src");
  }

  // A shot from the camera or the file picker waits for Kullan; null goes back to aiming (Yeniden çek).
  function review(f: File | null) {
    shot = f;
    draw(f && !isHeic(f) ? f : null); // a HEIC from the gallery goes into <img> only once decoded (#811)
    if (f && isHeic(f)) heicPreview(f).then((jpeg) => { if (!stopped && shot === f) draw(jpeg); }, () => {}); // Kullan still sends it
    auto = rearm(performance.now()); // a new aim never shoots at once
    holding = false;
    render();
    (f ? use : shutter).focus();
  }

  // `ready` is the frame that just passed the automatic hold. Every shot, automatic or not, waits for Kullan (row 23).
  async function take(ready?: HTMLCanvasElement) {
    if (video.readyState < 2) return;
    const image = await jpeg(ready ?? freeze(video)); // the shot is full size
    if (!image || stopped || shot) return; // a gallery pick may have come first
    flash.classList.remove("go");
    void flash.offsetWidth; // restart the flash
    flash.classList.add("go");
    playShutter();
    review(new File([image], `${slots[i]}-camera.jpg`, { type: "image/jpeg" }));
  }

  function keep() {
    shots[slots[i]!] = shot!;
    if (nextShot(i, slots.length) !== null) {
      if (lastUrl) URL.revokeObjectURL(lastUrl);
      lastUrl = drawable ? URL.createObjectURL(drawable) : "";
    }
    next();
  }

  // On to the next shot after Kullan or Atla; after the last one the run ends.
  function next() {
    const n = nextShot(i, slots.length);
    if (n === null) return finish();
    i = n;
    checks = captureChecks(null, slots[i]!);
    sharp = false;
    seen = null;
    turned = 0;
    review(null);
  }

  async function watch() {
    while (!stopped) {
      const slot = slots[i]!;
      if (!shot && video.readyState >= 2) {
        const frame = freeze(video);
        const a = await readFrame(frame, analyze);
        if (!stopped && !shot && slot === slots[i]) {
          checks = captureChecks(a, slot);
          seen = a;
          if (a && "slot" in a && slot !== "extra") turned = towardSide(a.angles.yaw, slot);
          sharp = !!a && "slot" in a && sharpOk(a.sharpness, recentBest(recent, performance.now(), a.sharpness)); // row 23
          const step = autoStep(auto, reading(a, aimState(checks, sharp, slot).ready), performance.now());
          if (step.act.kind === "hold" && step.act.since !== auto.holdSince) { // a new hold, or one restarted
            playTick();
            finder.classList.remove("sweep");
            void finder.offsetWidth; // restart the sweep
          }
          auto = step.state;
          holding = step.act.kind === "hold";
          render();
          if (step.act.kind === "shoot") await take(frame);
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
      void largest(s).finally(() => { if (!stopped) void watch(); });
    })
    .catch(() => { if (!stopped) done(shots, t.camDenied); }); // camera refused: straight to upload, saying why
  return stop;
}
