// The home head (decision 20): the FLAME mean head from GET /api/v1/demo/head.glb in the studio look, standing
// still like a piece in a shop window (MC's draft in #185). A fine light curtain sweeps over the nose by itself:
// left of it the head as it is, right of it with a demo change. Only the key light drifts. A still (hero.png)
// without WebGL; nothing when the API has neither. Never a user's head.
import * as THREE from "three";
import { applyLook } from "./look";
import { writeMeters } from "./mesh";
import { h } from "./dom";
import { type Head, loadHead } from "./viewer";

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

/**
 * The demo change on positions in mm (head frame, the face looks toward +Z), made like the draft's tool moves:
 * Gaussian weights around the dorsum and the tip; the hump moves along the dorsum normal, the projection along +Z,
 * the rotation turns the tip about an axis through a point behind the subnasale. Only for the home picture; the
 * editor's tools come from the job's tools.json. Landmarks are picked from the shape as the draft does.
 */
export function demoChange(mm: ArrayLike<number>, d = DEMO_CHANGE): Float64Array {
  const n = mm.length / 3, out = Float64Array.from(mm);
  const at = (i: number) => new THREE.Vector3(mm[3 * i]!, mm[3 * i + 1]!, mm[3 * i + 2]!);
  let tip = 0;
  for (let i = 0; i < n; i++) if (mm[3 * i + 2]! > mm[3 * tip + 2]!) tip = i;
  const P = at(tip);
  const pick = (ok: (v: THREE.Vector3) => boolean, fallback: THREE.Vector3) => {
    let best: THREE.Vector3 | null = null;
    for (let i = 0; i < n; i++) { const v = at(i); if (ok(v) && (!best || v.z < best.z)) best = v; }
    return best ?? fallback;
  };
  const N = pick((v) => Math.abs(v.x) < 1.5 && v.y > P.y + 15 && v.y < P.y + 45 && v.z > P.z - 40, P.clone().add(new THREE.Vector3(0, 30, -20)));
  const Sn = pick((v) => Math.abs(v.x) < 1.5 && v.y > P.y - 28 && v.y < P.y - 6 && v.z > P.z - 45, P.clone().add(new THREE.Vector3(0, -17, -15)));
  const dir = P.clone().sub(N).normalize();
  const nrm = new THREE.Vector3(0, dir.z, -dir.y);
  if (nrm.z < 0) nrm.negate(); // the dorsum normal, away from the face
  const D = N.clone().lerp(P, 0.42), pivot = new THREE.Vector3(0, Sn.y + 4, Sn.z - 6);
  const weight = (p: THREE.Vector3, c: THREE.Vector3, [sx, sy, sz]: number[]) => {
    const e = ((p.x - c.x) / sx!) ** 2 + ((p.y - c.y) / sy!) ** 2 + ((p.z - c.z) / sz!) ** 2;
    return e < 5 ? Math.exp(-e) : 0;
  };
  for (let i = 0; i < n; i++) {
    const p = at(i);
    const move = nrm.clone().multiplyScalar(d.dorsal_hump * weight(p, D, [7, 9, 8]));
    move.z += d.tip_projection * weight(p, P, [10, 9, 9]);
    const a = THREE.MathUtils.degToRad(d.tip_rotation * weight(p, P, [12, 11, 10])); // + lifts the tip
    const y = p.y - pivot.y, z = p.z - pivot.z;
    move.y += y * Math.cos(a) + z * Math.sin(a) - y;
    move.z += -y * Math.sin(a) + z * Math.cos(a) - z;
    out[3 * i] += move.x; out[3 * i + 1] += move.y; out[3 * i + 2] += move.z;
  }
  return out;
}

/** The scan-in runs on wall time from the moment the head is ready, 1.5 s at most (design #266): a slow machine or a
 * hidden tab skips ahead and shows the head at once instead of playing the scan late. */
export const SCAN_MS = 1500;

/** The scan-in on first load: the height in [lo, hi] above which the head shows, from the top down; null when done. */
export function scanCut(ms: number, lo: number, hi: number, total = SCAN_MS): number | null {
  if (ms >= total) return null;
  const r = Math.max(0, ms) / total;
  return hi - (hi - lo) * (1 - Math.pow(1 - r, 2.2));
}

/** Frees the geometry, materials and textures under `root`. */
function disposeTree(root: THREE.Object3D) {
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    o.geometry.dispose();
    for (const m of [o.material].flat()) {
      for (const v of Object.values(m)) if (v instanceof THREE.Texture) v.dispose();
      m.dispose();
    }
  });
}

function still(stage: HTMLElement) {
  const img = new Image();
  img.alt = "";
  img.className = "hero-still";
  img.onerror = () => img.remove();
  img.src = DEMO + "hero.png";
  stage.append(img);
}

/** Puts the head into `stage`. Returns a cleanup that stops the loop and frees the GPU memory. */
export function showHead(stage: HTMLElement): () => void {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch {
    still(stage);
    return () => {};
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.autoClear = false;
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(17, 1, 0.05, 5);
  const key = new THREE.DirectionalLight(0xffffff, 1);
  key.position.set(-1, 1, 1); // light falls from the upper left
  const keyHome = key.position.clone(), up = new THREE.Vector3(0, 1, 0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1), key);
  const pivot = new THREE.Group();
  pivot.rotation.y = POSE_YAW;
  scene.add(pivot);
  const curtain = document.createElement("div");
  curtain.className = "curtain";
  const cut = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0); // keeps what lies above the scan line
  let frame = 0, last = 0, freeLook = () => {}, stopped = false, t0 = 0, W = 1, H = 1, span: [number, number] = [0, 0];
  let before: THREE.Mesh | null = null, after: THREE.Mesh | null = null, tipLocal = new THREE.Vector3(), lo = 0, hi = 0;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const resize = () => {
    const r = stage.getBoundingClientRect();
    if (!r.width || !r.height) return;
    W = r.width; H = r.height;
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
    scene.updateMatrixWorld(true);
    const tipX = (before!.localToWorld(tipLocal.clone()).project(camera).x + 1) / 2 * W;
    const midX = (new THREE.Vector3().project(camera).x + 1) / 2 * W;
    span = curtainSpan(tipX, midX);
    if (calm) render(0); // reduced motion: one still frame, redrawn only when the size changes
  };
  const observer = new ResizeObserver(resize);
  const draw = (mesh: THREE.Mesh, x0: number, x1: number) => {
    before!.visible = mesh === before; after!.visible = mesh === after;
    renderer.setScissor(x0, 0, Math.max(0, x1 - x0), H);
    renderer.clear();
    renderer.render(scene, camera);
  };
  // Scan-in first (the head builds from the top down, all "before"), then the curtain sweeps by itself.
  const render = (ms: number) => {
    const y = calm ? null : scanCut(ms, lo, hi);
    cut.constant = y === null ? -lo + 1 : -y;
    curtain.classList.toggle("on", y === null);
    const t = calm || y !== null ? 0 : (ms - SCAN_MS) / 1000;
    key.position.copy(keyHome).applyAxisAngle(up, Math.sin(t * 0.35) * 0.16); // the light moves, not the head
    const x = y !== null ? W : span[0] + (span[1] - span[0]) * (calm ? 0.5 : sweep(t));
    curtain.style.setProperty("--x", `${x}px`);
    renderer.setScissorTest(true);
    draw(before!, 0, x);
    draw(after!, x, W);
    renderer.setScissorTest(false);
  };
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    if (!frameDue(now, last)) return;
    last = now;
    render(performance.now() - t0);
  };
  loadHead(DEMO + "head.glb").then((head) => {
    if (stopped) return disposeTree(head.scene);
    const box = new THREE.Box3().setFromObject(head.scene);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    head.scene.position.sub(center);
    [lo, hi] = [-size.y / 2 - 0.01, size.y / 2 + 0.01];
    pivot.add(head.scene);
    freeLook = applyLook(renderer, scene, head.mesh);
    for (const m of [head.mesh.material].flat()) m.clippingPlanes = [cut];
    before = head.mesh;
    after = new THREE.Mesh(head.mesh.geometry.clone(), head.mesh.material);
    after.frustumCulled = false;
    const pos = after.geometry.getAttribute("position") as THREE.BufferAttribute;
    writeMeters(demoChange(head.base), pos.array as Float32Array);
    after.geometry.computeVertexNormals();
    before.parent!.add(after);
    after.position.copy(before.position); after.quaternion.copy(before.quaternion); after.scale.copy(before.scale);
    let tip = 0;
    for (let i = 0; i < head.base.length / 3; i++) if (head.base[3 * i + 2]! > head.base[3 * tip + 2]!) tip = i;
    tipLocal = new THREE.Vector3().fromBufferAttribute(before.geometry.getAttribute("position") as THREE.BufferAttribute, tip);
    const dist = (Math.max(size.y, size.z) * 0.72) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    camera.position.set(0, size.y * 0.04, dist);
    camera.lookAt(0, 0, 0);
    stage.prepend(renderer.domElement);
    stage.append(curtain);
    observer.observe(stage);
    resize();
    t0 = performance.now();
    if (!calm) frame = requestAnimationFrame(tick);
  }).catch(() => { if (!stopped) still(stage); });
  return () => {
    stopped = true;
    cancelAnimationFrame(frame);
    observer.disconnect();
    freeLook();
    disposeTree(scene); // the two heads share one material; disposing it twice is harmless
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

/** The draft's picture studio: the head turned about a point 10 cm behind the nose tip, seen from 90 cm. */
function studio(head: Head, renderer: THREE.WebGLRenderer, w: number, h: number) {
  renderer.setSize(w, h, false);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, w / h, 0.05, 5);
  const key = new THREE.DirectionalLight(0xffffff, 1);
  key.position.set(-1, 1, 1);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1), key);
  let tip = 0;
  for (let i = 0; i < head.base.length / 3; i++) if (head.base[3 * i + 2]! > head.base[3 * tip + 2]!) tip = i;
  head.scene.updateMatrixWorld(true);
  const P = head.mesh.localToWorld(new THREE.Vector3().fromBufferAttribute(head.mesh.geometry.getAttribute("position") as THREE.BufferAttribute, tip));
  const c = new THREE.Vector3(P.x, P.y + 0.008, P.z - 0.1);
  const pivot = new THREE.Group();
  pivot.position.copy(c);
  head.scene.position.sub(c);
  pivot.add(head.scene);
  scene.add(pivot);
  const free = applyLook(renderer, scene, head.mesh);
  camera.position.set(c.x, c.y + 0.02, c.z + 0.9);
  camera.lookAt(c.x, c.y - 0.014, c.z);
  return { scene, camera, pivot, free };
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
  const head = await loadHead(DEMO + "head.glb");
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  const s = studio(head, renderer, w, h), fade = document.createElement("canvas"), out: Record<number, string> = {};
  fade.width = w; fade.height = h;
  try {
    for (const y of yaws) {
      s.pivot.rotation.set(0, THREE.MathUtils.degToRad(y), 0);
      renderer.render(s.scene, s.camera);
      out[y] = faded(renderer.domElement, fade);
    }
  } finally {
    s.free(); disposeTree(s.scene); renderer.dispose(); renderer.forceContextLoss();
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
  const head = await loadHead(DEMO + "head.glb"), W = 480, H = 600;
  const canvas = h("canvas", { width: String(W), height: String(H), "aria-hidden": "true" }) as HTMLCanvasElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const s = studio(head, renderer, W, H);
  s.pivot.rotation.y = Math.PI / 2;
  const pos = head.mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
  const input = h("input", { type: "range", min: String(HUMP.min), max: String(HUMP.max), step: String(HUMP.step),
    value: String(HUMP.start), "aria-label": tool }) as HTMLInputElement;
  const out = h("b"), row = h("div", { class: "row hint" }, h("div", {}, h("span", {}, tool), out), input);
  const chips = labels.map((_, i) => h("button", { type: "button", "data-ba": String(i) }));
  box.replaceChildren(h("div", { class: "edit" }, canvas, h("div", { class: "chips", role: "group" }, ...chips), row));
  let after = true, queued = 0;
  const draw = () => {
    queued = 0;
    const v = onGrid(+input.value), shown = shownValue(after, v), [lo, hi] = fillSpan(v);
    writeMeters(demoChange(head.base, { dorsal_hump: shown, tip_rotation: 0, tip_projection: 0 }), pos.array as Float32Array);
    pos.needsUpdate = true;
    head.mesh.geometry.computeVertexNormals();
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
  return () => { cancelAnimationFrame(queued); s.free(); disposeTree(s.scene); renderer.dispose(); renderer.forceContextLoss(); };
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
