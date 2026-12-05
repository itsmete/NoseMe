// Stills of the CC0 demo head (DECISIONS row 27, demo-head.ts) for the upload screen (#183) and the camera: the faint
// guide in an empty slot, the video tile's head turning right to left, and the tips example. Never a user's head.
// Loaded on demand, so three.js stays out of the first download; without the demo head (404, no WebGL) the
// silhouettes stay and stand still.
import * as THREE from "three";
import { loadDemoHead, pictureStudio } from "./demo-head";

/** Where the still fades out, as shares of its height: opaque above the first, clear below the second (#242). */
export const FADE = [0.7, 0.94] as const;

/** One PNG data URL per yaw in degrees (positive shows the person's right cheek), or null when it cannot be made. */
export async function demoStills(yaws: number[], w = 360, h = 440): Promise<Record<number, string> | null> {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  } catch { return null; }
  try {
    const head = await loadDemoHead();
    renderer.setPixelRatio(1);
    const st = pictureStudio(head, renderer, w, h);
    // The neck ends in a cut that shows on turned heads: each still fades out below the chin (#242).
    const fade = document.createElement("canvas");
    fade.width = w;
    fade.height = h;
    const g = fade.getContext("2d");
    if (!g) return null;
    const out: Record<number, string> = {};
    for (const y of yaws) {
      st.pivot.rotation.y = (y * Math.PI) / 180;
      renderer.render(st.scene, st.camera);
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
    st.free(); // the shared head stays for the other demo pictures
    return out;
  } catch {
    return null;
  } finally {
    renderer.dispose();
    renderer.forceContextLoss();
  }
}
