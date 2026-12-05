// The home head (decision 20): the FLAME mean head from GET /api/v1/demo/head.glb in the studio look, turning
// slowly; a still (hero.png) without WebGL; nothing when the API has neither. Never a user's head.
import * as THREE from "three";
import { applyLook } from "./look";
import { loadHead } from "./viewer";

export const DEMO = "/api/v1/demo/";
const FPS = 30;

/** Yaw in radians at `seconds`: a slow swing of ±0.45 rad, one round every 16 s. */
export function heroYaw(seconds: number): number {
  return 0.45 * Math.sin((2 * Math.PI * seconds) / 16);
}

/** Whether a frame is due: at most `fps` frames a second. */
export function frameDue(now: number, last: number, fps = FPS): boolean {
  return now - last >= 1000 / fps - 1;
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
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(17, 1, 0.05, 5);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1), new THREE.DirectionalLight(0xffffff, 1));
  const pivot = new THREE.Group();
  scene.add(pivot);
  let frame = 0, last = 0, freeLook = () => {}, stopped = false;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const resize = () => {
    const r = stage.getBoundingClientRect();
    if (!r.width || !r.height) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
    if (calm) draw(0); // reduced motion: one still frame, redrawn only when the size changes
  };
  const observer = new ResizeObserver(resize);
  const draw = (now: number) => {
    pivot.rotation.y = calm ? 0.35 : heroYaw(now / 1000);
    renderer.render(scene, camera);
  };
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    if (!frameDue(now, last)) return;
    last = now;
    draw(now);
  };
  loadHead(DEMO + "head.glb").then((head) => {
    if (stopped) return disposeTree(head.scene);
    const box = new THREE.Box3().setFromObject(head.scene);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    head.scene.position.sub(center);
    pivot.add(head.scene);
    const dist = (size.y * 0.62) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    camera.position.set(0, size.y * 0.04, dist);
    camera.lookAt(0, 0, 0);
    freeLook = applyLook(renderer, scene, head.mesh);
    stage.prepend(renderer.domElement);
    observer.observe(stage);
    resize();
    if (!calm) frame = requestAnimationFrame(tick);
  }).catch(() => { if (!stopped) still(stage); });
  return () => {
    stopped = true;
    cancelAnimationFrame(frame);
    observer.disconnect();
    freeLook();
    disposeTree(scene);
    renderer.dispose();
    renderer.forceContextLoss();
  };
}
