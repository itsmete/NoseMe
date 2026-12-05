// The home head (DECISIONS row 27): the CC0 demo head from GET /api/v1/demo/head.glb (demo-head.ts) in the studio
// look, standing still like a piece in a shop window (MC's draft in #185). A fine light curtain sweeps over the nose by
// itself: left of it the head as it is, right of it with a demo change made by the head's own nose morphs. Only the key
// light drifts. A still (hero.png) without WebGL or the head; nothing when the API has neither. Never a user's head.
import * as THREE from "three";
import { h } from "./dom";
import { type DemoCopy, loadDemoHead, pictureCenter, pictureStudio, studio } from "./demo-head";

export const DEMO = "/api/v1/demo/";
const FPS = 30;
/** Three quarters: the nose line against the light background (the draft's pose). */
const POSE_YAW = -1.12;

/** Whether a frame is due: at most `fps` frames a second. */
export function frameDue(now: number, last: number, fps = FPS): boolean {
  return now - last >= 1000 / fps - 1;
}

const ease = (t: number) => t * t * (3 - 2 * t);

/** The curtain's place in its span at `seconds`, 0 to 1: a 9 s loop of moves and holds at both ends. */
export function sweep(seconds: number): number {
  const p = (((seconds % 9) + 9) % 9) / 9;
  if (p < 0.18) return 1;
  if (p < 0.42) return 1 - ease((p - 0.18) / 0.24);
  if (p < 0.62) return 0;
  if (p < 0.86) return ease((p - 0.62) / 0.24);
  return 1;
}

/** The pixel span the curtain sweeps: from a little past the nose tip to halfway to the head's middle. Sorted. */
export function curtainSpan(tipX: number, midX: number): [number, number] {
  const dir = Math.sign(tipX - midX) || -1;
  const a = tipX + dir * 30, b = tipX + (midX - tipX) * 0.5;
  return a < b ? [a, b] : [b, a];
}

/** The draft's demo change (#185): a smaller hump, the tip turned up and a little forward. */
export const DEMO_CHANGE = { dorsal_hump: -3.4, tip_rotation: 8, tip_projection: 1 };

/** The scan-in runs on wall time from the moment the head is ready, 1.5 s at most (design #266): a slow machine or a
 * hidden tab skips ahead and shows the head at once instead of playing the scan late. */
export const SCAN_MS = 1500;

/** The scan line's span in world mm. The pivot sits at the centre and the head at minus the centre, so the world
 * height is the head's own (about 1400 to 1850 mm on the CC0 file); a little room past both ends for the band. */
export const scanRange = (range: [number, number]): [number, number] => [range[0] - 4, range[1] + 4];

/** The scan-in on first load: the height in [lo, hi] above which the head shows, from the top down; null when done. */
export function scanCut(ms: number, lo: number, hi: number, total = SCAN_MS): number | null {
  if (ms >= total) return null;
  const r = Math.max(0, ms) / total;
  return hi - (hi - lo) * (1 - Math.pow(1 - r, 2.2));
}

/** hero.png where there is no 3D head; `none` once that is missing too, so home can drop the empty card. */
function still(stage: HTMLElement, none: () => void) {
  const img = new Image();
  img.alt = "";
  img.className = "hero-still";
  img.onerror = () => { img.remove(); none(); };
  img.src = DEMO + "hero.png";
  stage.append(img);
}

/** Puts the head into `stage`; `none` runs when neither the head nor its still can be shown. Returns a cleanup that
 * stops the loop and frees the GPU memory. */
export function showHead(stage: HTMLElement, none: () => void = () => {}): () => void {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch {
    still(stage, none);
    return () => {};
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.autoClear = false;
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(17, 1, 50, 5000); // mm
  const up = new THREE.Vector3(0, 1, 0);
  const pivot = new THREE.Group();
  pivot.rotation.set(0.02, POSE_YAW, 0);
  scene.add(pivot);
  const curtain = document.createElement("div");
  curtain.className = "curtain";
  const cut = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0); // keeps what lies above the scan line
  let frame = 0, last = 0, free = () => {}, stopped = false, t0 = 0, W = 1, H = 1, span: [number, number] = [0, 0], shadows = false;
  let key: THREE.DirectionalLight | null = null, keyHome = new THREE.Vector3();
  let before: DemoCopy | null = null, after: DemoCopy | null = null, tip = new THREE.Vector3(), lo = 0, hi = 0;
  const center = new THREE.Vector3();
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const resize = () => {
    const r = stage.getBoundingClientRect();
    if (!r.width || !r.height) return;
    W = r.width; H = r.height;
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
    scene.updateMatrixWorld(true);
    const tipX = (before!.group.localToWorld(tip.clone()).project(camera).x + 1) / 2 * W;
    const midX = (center.clone().project(camera).x + 1) / 2 * W;
    span = curtainSpan(tipX, midX);
    if (calm) render(SCAN_MS); // reduced motion: one still frame, redrawn only when the size changes
  };
  const observer = new ResizeObserver(resize);
  const draw = (show: THREE.Group, x0: number, x1: number) => {
    before!.group.visible = show === before!.group; after!.group.visible = show === after!.group;
    renderer.setScissor(x0, 0, Math.max(0, x1 - x0), H);
    renderer.clear();
    renderer.render(scene, camera);
  };
  // Scan-in first (the head builds from the top down, all "before"), then shadows and the curtain sweeps by itself.
  const render = (ms: number) => {
    const y = calm ? null : scanCut(ms, lo, hi);
    cut.constant = y === null ? 1e4 : -y;
    if (y === null && !shadows) { shadows = true; before!.castShadows(true); after!.castShadows(true); }
    curtain.classList.toggle("on", y === null);
    const t = calm || y !== null ? 0 : (ms - SCAN_MS) / 1000;
    key!.position.copy(keyHome).sub(center).applyAxisAngle(up, Math.sin(t * 0.35) * 0.16).add(center); // the light moves, not the head
    const x = y !== null ? W : span[0] + (span[1] - span[0]) * (calm ? 0.5 : sweep(t));
    curtain.style.setProperty("--x", `${x}px`);
    renderer.setScissorTest(true);
    draw(before!.group, 0, x);
    draw(after!.group, x, W);
    renderer.setScissorTest(false);
  };
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    if (!frameDue(now, last)) return;
    last = now;
    render(performance.now() - t0);
  };
  loadDemoHead().then((head) => {
    if (stopped) return;
    const b = head.make(), a = head.make();
    a.setNose(DEMO_CHANGE);
    [before, after] = [b, a];
    tip = head.tip;
    center.copy(pictureCenter(tip));
    pivot.position.copy(center);
    for (const c of [b, a]) { c.group.position.copy(center).negate(); c.clip([cut]); c.castShadows(false); pivot.add(c.group); }
    [lo, hi] = scanRange(head.range);
    const s = studio(renderer, scene, center);
    key = s.key; keyHome = key.position.clone(); free = s.free;
    camera.position.set(center.x, center.y + 40, center.z + 1340);
    camera.lookAt(center.x, center.y - 4, center.z);
    stage.prepend(renderer.domElement);
    stage.append(curtain);
    observer.observe(stage);
    resize();
    t0 = performance.now();
    if (!calm) frame = requestAnimationFrame(tick);
  }).catch(() => { if (!stopped) still(stage, none); });
  return () => {
    stopped = true;
    cancelAnimationFrame(frame);
    observer.disconnect();
    before?.dispose(); after?.dispose(); free();
    renderer.dispose();
    renderer.forceContextLoss();
  };
}

// ---------- How it works (#252): pictures of the steps, drawn once from the same demo head, never a user's ----------

/** The yaws in degrees the pictures need: the three prints and the mesh. 0 is the front; the profile is live. */
export const STEP_YAWS = [0, 45, -45, 30];

/** The three prints of step 1, as in the draft: the front, then the two three-quarter turns, each with its tag. */
export function prints(tags: readonly string[]): [number, string][] {
  return [[0, tags[0]!], [45, tags[1]!], [-45, tags[2]!]];
}

/** A value in mm the Turkish way, as the editor writes it: a real minus, a comma, one decimal. */
export function mmLabel(v: number): string {
  const r = Math.round(v * 10) / 10;
  return `${r < 0 ? "−" : r > 0 ? "+" : ""}${Math.abs(r).toFixed(1).replace(".", ",")} mm`;
}

const OK = '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 6.3l2.2 2.2L9.5 3.8"/></svg>';
export const RING = '<svg viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="4.4" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';
export const DISC = '<svg viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill="currentColor"/></svg>';

/** An element with a fixed icon (our own markup) and then text, set as text. */
export function withIcon(tag: string, svg: string, text: string): HTMLElement {
  const el = document.createElement(tag);
  el.innerHTML = svg;
  el.append(text);
  return el;
}

/** Each picture fades out below the chin, so the neck cut of the template does not show (the draft, MC 5 Dec). */
function faded(src: HTMLCanvasElement, fade: HTMLCanvasElement): string {
  const g = fade.getContext("2d")!, { width: w, height: h } = fade;
  g.globalCompositeOperation = "copy";
  g.drawImage(src, 0, 0, w, h);
  const gr = g.createLinearGradient(0, h * 0.7, 0, h * 0.94);
  gr.addColorStop(0, "#000"); gr.addColorStop(1, "rgba(0, 0, 0, 0)");
  g.globalCompositeOperation = "destination-in";
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
  return fade.toDataURL("image/png");
}

/** Renders the demo head once per yaw into PNG data URLs, then frees the GPU. */
export async function stepPictures(yaws: number[], w = 480, h = 600): Promise<Record<number, string>> {
  const head = await loadDemoHead();
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  const s = pictureStudio(head, renderer, w, h), fade = document.createElement("canvas"), out: Record<number, string> = {};
  fade.width = w; fade.height = h;
  try {
    for (const y of yaws) {
      s.pivot.rotation.set(0, THREE.MathUtils.degToRad(y), 0);
      renderer.render(s.scene, s.camera);
      out[y] = faded(renderer.domElement, fade);
    }
  } finally {
    s.free(); renderer.dispose(); renderer.forceContextLoss();
  }
  return out;
}

const img = (src: string, cls = "") => { const i = new Image(); i.alt = ""; i.src = src; if (cls) i.className = cls; return i; };

// ---------- Step 3, live (#255): the dorsal hump slider moves the nose on the demo head's profile ----------

/** The editor's dorsal hump range (tools.json): −4 to +2 mm in 0,1 mm steps. The row starts at −2 mm. */
export const HUMP = { min: -4, max: 2, step: 0.1, start: -2 };

/** A slider value on the tool's grid: rounded to the step, then kept inside the range. */
export function onGrid(v: number, { min, max, step } = HUMP): number {
  const r = Math.round((Math.min(max, Math.max(min, v)) - min) / step) * step + min;
  return Math.round(r * 1e6) / 1e6;
}

/** What the profile shows: the value with Sonrası pressed, the head as it is (0) with Öncesi. */
export const shownValue = (after: boolean, v: number) => (after ? v : 0);

/** aria-pressed of [Öncesi, Sonrası]: exactly one is down. */
export const pressed = (after: boolean): [boolean, boolean] => [!after, after];

/** The track fill in percent, from 0 mm to the value either way, as in the editor. */
export function fillSpan(v: number, { min, max } = HUMP): [number, number] {
  const p = ((v - min) / (max - min)) * 100, zero = ((0 - min) / (max - min)) * 100;
  return [Math.min(p, zero), Math.max(p, zero)];
}

/** Puts the live profile into `box`. Draws only when the value changes. Returns a cleanup that frees the GPU. */
async function liveEdit(box: HTMLElement, tool: string, labels: [string, string]): Promise<() => void> {
  const head = await loadDemoHead(), W = 480, H = 600;
  const canvas = h("canvas", { width: String(W), height: String(H), "aria-hidden": "true" }) as HTMLCanvasElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const s = pictureStudio(head, renderer, W, H);
  s.pivot.rotation.y = Math.PI / 2;
  const input = h("input", { type: "range", min: String(HUMP.min), max: String(HUMP.max), step: String(HUMP.step),
    value: String(HUMP.start), "aria-label": tool }) as HTMLInputElement;
  const out = h("b"), row = h("div", { class: "row hint" }, h("div", {}, h("span", {}, tool), out), input);
  const chips = labels.map((_, i) => h("button", { type: "button", "data-ba": String(i) }));
  box.replaceChildren(h("div", { class: "edit" }, canvas, h("div", { class: "chips", role: "group" }, ...chips), row));
  let after = true, queued = 0;
  const draw = () => {
    queued = 0;
    const v = onGrid(+input.value), shown = shownValue(after, v), [lo, hi] = fillSpan(v);
    s.copy.setNose({ dorsal_hump: shown });
    renderer.render(s.scene, s.camera);
    out.textContent = mmLabel(shown);
    input.setAttribute("aria-valuetext", mmLabel(v));
    input.style.setProperty("--fill", `linear-gradient(90deg, transparent ${lo}%, var(--ink) ${lo}%, var(--ink) ${hi}%, transparent ${hi}%)`);
    pressed(after).forEach((on, i) => {
      const c = chips[i]!;
      c.setAttribute("aria-pressed", String(on));
      c.innerHTML = on ? DISC : RING;
      c.append(labels[i]!);
    });
  };
  input.addEventListener("input", () => {
    row.classList.remove("hint");
    after = true;
    queued ||= requestAnimationFrame(draw);
  });
  chips.forEach((c, i) => c.addEventListener("click", () => { after = i === 1; draw(); }));
  draw();
  return () => { cancelAnimationFrame(queued); s.free(); renderer.dispose(); renderer.forceContextLoss(); };
}

/** Fills the three picture boxes of how it works. Without a head or WebGL they stay plain tiles. Returns a cleanup. */
export async function drawSteps(vis: HTMLElement[], tags: readonly string[], tool: string, before: string, after: string): Promise<() => void> {
  const [v0, v1, v2] = vis as [HTMLElement, HTMLElement, HTMLElement];
  const live = liveEdit(v2, tool, [before, after]).catch(() => { v2.replaceChildren(); return () => {}; });
  try {
    const I = await stepPictures(STEP_YAWS);
    v0.replaceChildren(h("div", { class: "prints" }, ...prints(tags).map(([y, t]) => h("div", { class: "print" }, img(I[y]!), withIcon("span", OK, t)))));
    const mask = h("i");
    mask.style.setProperty("--m", `url(${I[30]})`);
    v1.replaceChildren(h("div", { class: "mesh" }, img(I[30]!), img(I[30]!, "g"), mask, h("b")));
  } catch {
    v0.replaceChildren(); v1.replaceChildren();
  }
  return live;
}
