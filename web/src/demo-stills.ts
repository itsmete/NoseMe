// Stills of the demo head (decision 20, GET /api/v1/demo/head.glb) for the upload screen (#183): the faint guide in
// an empty slot, the video tile's head turning right to left, and the tips example. Never a user's head. Loaded on
// demand, so three.js stays out of the first download; without the demo head (404, no WebGL) the glyphs stay.
import * as THREE from "three";
import { DEMO } from "./home-head";
import { applyLook } from "./look";
import { loadHead } from "./viewer";

/** Where the still fades out, as shares of its height: opaque above the first, clear below the second (#242). */
export const FADE = [0.7, 0.94] as const;

/** One PNG data URL per yaw in degrees (positive shows the person's right cheek), or null when it cannot be made. */
export async function demoStills(yaws: number[], w = 360, h = 440): Promise<Record<number, string> | null> {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  } catch { return null; }
  try {
    const head = await loadHead(DEMO + "head.glb");
    renderer.setPixelRatio(1);
    renderer.setSize(w, h, false);
    const scene = new THREE.Scene();
    const box = new THREE.Box3().setFromObject(head.scene), size = box.getSize(new THREE.Vector3());
    head.scene.position.sub(box.getCenter(new THREE.Vector3()));
    const pivot = new THREE.Group();
    pivot.add(head.scene);
    scene.add(pivot, new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1));
    const key = new THREE.DirectionalLight(0xffffff, 1);
    key.position.set(-1, 1, 1);
    scene.add(key);
    const free = applyLook(renderer, scene, head.mesh);
    const camera = new THREE.PerspectiveCamera(20, w / h, 0.01, 10);
    camera.position.set(0, size.y * 0.04, (size.y * 0.62) / Math.tan((10 * Math.PI) / 180));
    camera.lookAt(0, 0, 0);
    // The neck ends in a cut that shows on turned heads: each still fades out below the chin (#242).
    const fade = document.createElement("canvas");
    fade.width = w;
    fade.height = h;
    const g = fade.getContext("2d");
    if (!g) return null;
    const out: Record<number, string> = {};
    for (const y of yaws) {
      pivot.rotation.y = (y * Math.PI) / 180;
      renderer.render(scene, camera);
      g.globalCompositeOperation = "copy";
      g.drawImage(renderer.domElement, 0, 0);
      const [from, to] = FADE;
      const gr = g.createLinearGradient(0, h * from, 0, h * to);
      gr.addColorStop(0, "#000");
      gr.addColorStop(1, "rgba(0, 0, 0, 0)");
      g.globalCompositeOperation = "destination-in";
      g.fillStyle = gr;
      g.fillRect(0, 0, w, h);
      out[y] = fade.toDataURL("image/png");
    }
    free();
    head.scene.traverse((o) => { if (o instanceof THREE.Mesh) { o.geometry.dispose(); [o.material].flat().forEach((m) => m.dispose()); } });
    return out;
  } catch {
    return null;
  } finally {
    renderer.dispose();
    renderer.forceContextLoss();
  }
}
