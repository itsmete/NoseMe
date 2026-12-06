// 3D viewer (F5): head.glb with three.js, bundled from npm so the LAN demo works offline. Drag or one finger
// turns the head, wheel or pinch zooms, right drag or two fingers pan. It draws only when something changes.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ease, type Pose, poseAt } from "./camera";
import { type CompareMode, layout, paneFov, stacked } from "./compare";
import { diffMaterial, fadeStep } from "./diffmap";
import { applyLook } from "./look";
import { mmFromMeters, writeMeters } from "./mesh";
import { computeNormals, normalPlan, partialNormals, weldGroups, type NormalPlan } from "./tools";
import type { View } from "./types";

export interface Head {
  mesh: THREE.Mesh;
  scene: THREE.Object3D;
  base: Float64Array; // unedited positions in mm, the input of applyTools
}

/** Loads the GLB and finds mesh 0, primitive 0: the vertices that tools.json indexes (ML_INTERFACE section 1). */
export async function loadHead(url: string): Promise<Head> {
  const gltf = await new GLTFLoader().loadAsync(url);
  let mesh: THREE.Mesh | undefined;
  gltf.scene.traverse((o) => {
    const ref = gltf.parser.associations.get(o);
    if (!mesh && o instanceof THREE.Mesh && ref?.meshes === 0 && (ref.primitives ?? 0) === 0) mesh = o;
  });
  if (!mesh) throw new Error("head.glb has no mesh 0");
  mesh.frustumCulled = false; // the nose may grow past the loaded bounding sphere
  const pos = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
  return { mesh, scene: gltf.scene, base: mmFromMeters(pos.array) };
}

export interface Viewer {
  el: HTMLElement;
  /** Show these positions (mm) on the head and light them with fresh normals. */
  setPositions(mm: Float64Array): void;
  /** From now on only these vertices move: new normals are worked out round them alone (design #416). */
  limitNormals(movable: Iterable<number>): void;
  /** Paint the head with the diff map from one move in mm per vertex instead of its texture, or back with null. */
  setDiff(mm: Float32Array | null): void;
  /** Draw positions (mm) from a view into a new canvas of this size. The screen and its positions do not change. */
  renderTo(view: View, mm: Float64Array, width: number, height: number): HTMLCanvasElement;
  /** Before and after (F8, F9): one head, the unedited head left and the edited one right, or a curtain at `split` (0 to 1). */
  setCompare(mode: CompareMode, split?: number): void;
  /** Called after every frame on screen, with the camera, for overlays. Returns a function that stops it. */
  onFrame(cb: (camera: THREE.PerspectiveCamera) => void): () => void;
  /** Jump to a view of views.json (mm). */
  setView(view: View): void;
  /** Swing the camera to a view in `ms` (none with reduced motion). A drag by the user stops the swing. */
  /** `exact` keeps the view's own distance (a camera saved from the screen), else it is framed brow to chin. */
  flyTo(view: View, ms?: number, exact?: boolean): void;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  render(): void;
  dispose(): void;
}

const meters = (v: View): Pose => ({
  position: v.position.map((c) => c / 1000) as Pose["position"],
  target: v.target.map((c) => c / 1000) as Pose["target"],
  up: v.up,
});

/**
 * The on-screen framing of the design (#230): brow to chin, the draft's camera at 530 mm with a 24° fov. At the
 * views.json fov the camera sits where it sees the same height, 530·tan 12° / tan(fov/2) mm from the target, along
 * the views.json line of sight. The sheet keeps the views.json cameras.
 */
export function framed(v: Pick<View, "position" | "target" | "up">, fovDeg: number): Pose {
  const p = meters(v as View), d = (0.53 * Math.tan((12 * Math.PI) / 180)) / Math.tan((fovDeg * Math.PI) / 360);
  const dir = p.position.map((c, i) => c - p.target[i]!), len = Math.hypot(...dir) || 1;
  return { ...p, position: p.target.map((c, i) => c + (dir[i]! / len) * d) as Pose["position"] };
}
/** A camera that sees a view (mm) at this aspect, for drawing off screen. */
export function viewCamera(view: View, fovDeg: number, aspect: number): THREE.PerspectiveCamera {
  const p = meters(view);
  const cam = new THREE.PerspectiveCamera(fovDeg, aspect, 0.01, 10);
  cam.up.set(...p.up).normalize();
  cam.position.set(...p.position);
  cam.lookAt(...p.target);
  cam.updateMatrixWorld();
  return cam;
}

/** True when rgb holds exactly one color per vertex. */
export const diffFits = (mm: ArrayLike<number>, vertexCount: number) => mm.length === vertexCount;

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The tone behind the head in the sheet's renders (the old stage colour). */
const SHEET_BG = new THREE.Color(0xeef0f3);

export function createViewer(head: Head, fovDeg: number): Viewer {
  const el = document.createElement("div");
  el.className = "viewer";
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); // the head sits on the page (#367)
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); // sharp enough, and a phone keeps its battery
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  el.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = null; // transparent on screen; the sheet's renders keep their tone (renderTo)
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6), head.scene);
  const camera = new THREE.PerspectiveCamera(fovDeg, 1, 0.01, 10);
  const light = new THREE.DirectionalLight(0xffffff, 1.4); // follows the camera, so the side in view is lit
  light.position.set(0.3, 0.4, 1);
  camera.add(light);
  scene.add(camera);
  const unlook = applyLook(renderer, scene, head.mesh); // #114: skin material, room light, tone curve

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = 0.15;
  controls.maxDistance = 2.5;
  const frameListeners = new Set<(camera: THREE.PerspectiveCamera) => void>();
  let mode: CompareMode = "single";
  let split = 0.5;
  let before: THREE.Mesh | null = null; // the unedited head, made on the first compare
  const size = new THREE.Vector2();
  const render = () => {
    renderer.getSize(size);
    const passes = layout(before ? mode : "single", size.x, size.y, split);
    el.dataset.stacked = String(mode === "side" && stacked(size.x, size.y)); // the after label moves to the lower pane
    renderer.setScissorTest(passes.length > 1);
    for (const p of passes) {
      head.mesh.visible = p.side === "after";
      if (before) before.visible = p.side === "before";
      renderer.setViewport(p.viewport.x, p.viewport.y, p.viewport.w, p.viewport.h);
      renderer.setScissor(p.scissor.x, p.scissor.y, p.scissor.w, p.scissor.h);
      camera.aspect = p.aspect; // the same camera for both sides, only the frame differs
      camera.fov = before && mode === "side" ? paneFov(fovDeg, p.aspect) : fovDeg; // a narrow pane keeps the profile
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    }
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, size.x, size.y);
    head.mesh.visible = true;
    if (before) before.visible = false;
    for (const cb of frameListeners) cb(camera);
  };
  controls.addEventListener("change", render);
  let swing = 0;
  controls.addEventListener("start", () => { cancelAnimationFrame(swing); swing = 0; });

  function place(p: Pose) {
    camera.up.set(...p.up).normalize();
    camera.position.set(...p.position);
    controls.target.set(...p.target);
    controls.update();
    render();
  }

  const geo = head.mesh.geometry;
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  if (!geo.getAttribute("normal")) geo.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3));
  const normal = geo.getAttribute("normal") as THREE.BufferAttribute;
  const index = geo.index?.array ?? Uint32Array.from({ length: pos.count }, (_, i) => i);
  const group = weldGroups(head.base);

  const resize = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = el;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    render();
  });
  resize.observe(el);

  let shown: Float64Array = head.base; // the positions on screen, restored after renderTo
  // After the first full pass, only the part the tools can move gets new normals: ~1 ms instead of ~8 (design #416).
  let plan: NormalPlan | null = null, acc: Float64Array<ArrayBuffer> | undefined;
  function write(mm: Float64Array) {
    writeMeters(mm, pos.array as Float32Array);
    if (plan) partialNormals(mm, index, group, plan, normal.array as Float32Array, acc);
    else computeNormals(mm, index, group, normal.array as Float32Array);
    pos.needsUpdate = true;
    normal.needsUpdate = true;
  }
  function setPositions(mm: Float64Array) {
    shown = mm;
    write(mm);
    render();
  }

  const textured = head.mesh.material;
  let painted: THREE.Material | null = null;
  // The map fades in, biggest moves first, and out again (design #275); the skin comes back once it is gone.
  const fade = { value: 0 };
  let fadeGoal = 0, fadeFrame = 0, fadeLast = 0;
  function runFade() {
    if (fadeFrame || fade.value === fadeGoal) return;
    fadeLast = performance.now();
    const step = (now: number) => {
      fade.value = fadeStep(fade.value, fadeGoal, (now - fadeLast) / 1000, reducedMotion());
      fadeLast = now;
      if (fade.value === 0) head.mesh.material = textured;
      render();
      fadeFrame = fade.value === fadeGoal ? 0 : requestAnimationFrame(step);
    };
    fadeFrame = requestAnimationFrame(step);
  }
  function setDiff(mm: Float32Array | null) {
    fadeGoal = mm ? 1 : 0;
    runFade();
    if (!mm) return;
    if (!diffFits(mm, pos.count)) throw new Error(`setDiff needs ${pos.count} numbers, got ${mm.length}`);
    const attr = geo.getAttribute("dmm") as THREE.BufferAttribute | undefined;
    if (attr) {
      (attr.array as Float32Array).set(mm);
      attr.needsUpdate = true;
    } else geo.setAttribute("dmm", new THREE.BufferAttribute(Float32Array.from(mm), 1));
    painted ??= diffMaterial([textured].flat()[0]!, fade); // the bands lie on the textured skin (#216)
    head.mesh.material = painted;
    render();
  }

  /** A second mesh with the base positions and their normals; it shares the texture and the faces. */
  function makeBefore() {
    const g = geo.clone();
    const bp = g.getAttribute("position") as THREE.BufferAttribute;
    writeMeters(head.base, bp.array as Float32Array);
    computeNormals(head.base, index, group, (g.getAttribute("normal") as THREE.BufferAttribute).array as Float32Array);
    const m = new THREE.Mesh(g, textured);
    m.position.copy(head.mesh.position);
    m.quaternion.copy(head.mesh.quaternion);
    m.scale.copy(head.mesh.scale);
    m.frustumCulled = false;
    m.visible = false;
    (head.mesh.parent ?? head.scene).add(m);
    return m;
  }

  function setCompare(next: CompareMode, at = split) {
    mode = next;
    split = at;
    if (mode !== "single") before ??= makeBefore();
    render();
  }

  function renderTo(view: View, mm: Float64Array, width: number, height: number) {
    const before = new THREE.Vector2();
    renderer.getSize(before);
    const cam = viewCamera(view, fovDeg, width / height);
    cam.add(light.clone()); // the same camera light as on screen
    scene.add(cam);
    write(mm);
    renderer.setSize(width, height, false);
    const onScreen = head.mesh.material;
    head.mesh.material = textured; // the skin only: never the diff bands, even mid-fade (DK code check D)
    scene.background = SHEET_BG; // the Pafta cells take this tone from the render's corner
    renderer.render(scene, cam);
    scene.background = null;
    head.mesh.material = onScreen;
    const out = document.createElement("canvas");
    out.width = width;
    out.height = height;
    // Copy in the same task as the draw: the WebGL buffer is only safe to read before the browser shows it.
    out.getContext("2d")!.drawImage(renderer.domElement, 0, 0, width, height);
    scene.remove(cam);
    renderer.setSize(before.x, before.y, false);
    write(shown);
    render();
    return out;
  }
  // Our own normals from the start, so the first slider move does not change the shading.
  setPositions(head.base);

  return {
    el, camera, controls, renderer, scene, render, setPositions, setDiff, renderTo, setCompare,
    limitNormals(movable) { plan = normalPlan(index, group, movable); acc = new Float64Array(3 * plan.size); },
    onFrame(cb) {
      frameListeners.add(cb);
      return () => frameListeners.delete(cb);
    },
    setView(view) {
      cancelAnimationFrame(swing);
      place(framed(view, fovDeg));
    },
    flyTo(view, ms = 500, exact = false) {
      cancelAnimationFrame(swing);
      const to = exact ? meters(view) : framed(view, fovDeg);
      if (ms <= 0 || reducedMotion()) return place(to);
      const from: Pose = {
        position: camera.position.toArray(), target: controls.target.toArray(), up: camera.up.toArray(),
      };
      const start = performance.now();
      const step = (now: number) => {
        const t = Math.min(1, (now - start) / ms);
        place(poseAt(from, to, ease(t)));
        swing = t < 1 ? requestAnimationFrame(step) : 0;
      };
      swing = requestAnimationFrame(step);
    },
    dispose() {
      cancelAnimationFrame(swing);
      cancelAnimationFrame(fadeFrame);
      resize.disconnect();
      frameListeners.clear();
      unlook();
      controls.dispose();
      // Free the GPU copies of the head too, or every reopened editor keeps one more.
      head.mesh.material = textured;
      head.scene.traverse((o) => {
        if (!(o instanceof THREE.Mesh)) return;
        o.geometry.dispose();
        for (const m of [o.material].flat()) {
          for (const v of Object.values(m)) if (v instanceof THREE.Texture) v.dispose();
          m.dispose();
        }
      });
      painted?.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      el.remove();
    },
  };
}
