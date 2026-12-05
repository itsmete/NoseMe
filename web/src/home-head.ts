// The home head (decision 20): the FLAME mean head from GET /api/v1/demo/head.glb in the studio look, standing
// still like a piece in a shop window (MC's draft in #185). A fine light curtain sweeps over the nose by itself:
// left of it the head as it is, right of it with a demo change. Only the key light drifts. A still (hero.png)
// without WebGL; nothing when the API has neither. Never a user's head.
import * as THREE from "three";
import { applyLook } from "./look";
import { writeMeters } from "./mesh";
import { loadHead } from "./viewer";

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

/** The scan-in on first load (2.2 s): the height in [lo, hi] above which the head shows, from the top down; null when done. */
export function scanCut(ms: number, lo: number, hi: number, total = 2200): number | null {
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
  let frame = 0, last = 0, freeLook = () => {}, stopped = false, t0 = -1, W = 1, H = 1, span: [number, number] = [0, 0];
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
    const t = calm || y !== null ? 0 : (ms - 2200) / 1000;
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
    if (t0 < 0) t0 = now;
    render(now - t0);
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
