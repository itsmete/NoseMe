// 3D viewer (F5): head.glb with three.js, bundled from npm so the LAN demo works offline. Drag or one finger
// turns the head, wheel or pinch zooms, right drag or two fingers pan. It draws only when something changes.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ease, type Pose, poseAt } from "./camera";
import { mmFromMeters, writeMeters } from "./mesh";
import { computeNormals, weldGroups } from "./tools";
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
  /** Jump to a view of views.json (mm). */
  setView(view: View): void;
  /** Swing the camera to a view in `ms` (none with reduced motion). A drag by the user stops the swing. */
  flyTo(view: View, ms?: number): void;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  render(): void;
  dispose(): void;
}

const meters = (v: View): Pose => ({
  position: v.position.map((c) => c / 1000) as Pose["position"],
  target: v.target.map((c) => c / 1000) as Pose["target"],
  up: v.up,
});
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function createViewer(head: Head, fovDeg: number): Viewer {
  const el = document.createElement("div");
  el.className = "viewer";
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); // sharp enough, and a phone keeps its battery
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  el.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeef0f3);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6), head.scene);
  const camera = new THREE.PerspectiveCamera(fovDeg, 1, 0.01, 10);
  const light = new THREE.DirectionalLight(0xffffff, 1.4); // follows the camera, so the side in view is lit
  light.position.set(0.3, 0.4, 1);
  camera.add(light);
  scene.add(camera);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = 0.15;
  controls.maxDistance = 2.5;
  const render = () => renderer.render(scene, camera);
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

  function setPositions(mm: Float64Array) {
    writeMeters(mm, pos.array as Float32Array);
    computeNormals(mm, index, group, normal.array as Float32Array);
    pos.needsUpdate = true;
    normal.needsUpdate = true;
    render();
  }
  // Our own normals from the start, so the first slider move does not change the shading.
  setPositions(head.base);

  return {
    el, camera, controls, render, setPositions,
    setView(view) {
      cancelAnimationFrame(swing);
      place(meters(view));
    },
    flyTo(view, ms = 500) {
      cancelAnimationFrame(swing);
      const to = meters(view);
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
      resize.disconnect();
      controls.dispose();
      renderer.dispose();
      el.remove();
    },
  };
}
