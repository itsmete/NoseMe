// "Orijinal çizgi" (design #394, drafts/tool-panel.html originalProfile): the nose as it was, a dashed line in the
// midline seen from the side, on its own switch beside "Orijinal görüntü". Off by default; remembered in this browser.
import * as THREE from "three";
import type { LandmarksFile } from "./measure";
import type { Vec3 } from "./types";
import type { Viewer } from "./viewer";

const KEY = "noseme.origLine";

/** The unedited midline from 18 mm over nasion down to 2 mm under the upper lip: per half-mm row, the point furthest
 *  out (largest z), within 1,2 mm of the midline and no deeper than 25 mm behind the subnasale. Top to bottom. */
export function originalProfile(base: ArrayLike<number>, file: LandmarksFile): Vec3[] {
  const L = file.points, n = L.nasion?.position, lip = L.labrale_superius?.position, sn = L.subnasale?.position;
  if (!n || !lip || !sn) return [];
  const top = n[1] + 18, bottom = lip[1] - 2, rows = new Map<number, Vec3>();
  for (let i = 0; i < base.length / 3; i++) {
    const x = base[3 * i]!, y = base[3 * i + 1]!, z = base[3 * i + 2]!;
    if (Math.abs(x) > 1.2 || y > top || y < bottom || z < sn[2] - 25) continue;
    const k = Math.round(y * 2), had = rows.get(k);
    if (!had || had[2] < z) rows.set(k, [0, y, z]);
  }
  return [...rows.entries()].sort((a, b) => b[0] - a[0]).map(([, p]) => p);
}

export const savedOrigLine = (store: Pick<Storage, "getItem"> | null = globalThis.localStorage ?? null) => {
  try { return store?.getItem(KEY) === "1"; } catch { return false; }
};

/** The overlay: drawn on each frame while the switch is on, something changed and the camera looks from the side. */
export function origLine(viewer: Viewer, mesh: THREE.Object3D, base: ArrayLike<number>, file: LandmarksFile, changed: () => boolean) {
  const NS = "http://www.w3.org/2000/svg", el = document.createElementNS(NS, "svg"), path = document.createElementNS(NS, "path");
  el.setAttribute("class", "orig-line");
  el.setAttribute("aria-hidden", "true");
  path.setAttribute("class", "orig");
  el.append(path);
  viewer.el.append(el);
  let on = savedOrigLine(), pts: Vec3[] | null = null;
  const v = new THREE.Vector3(), dir = new THREE.Vector3();
  const off = viewer.onFrame((camera) => {
    const w = viewer.el.clientWidth, h = viewer.el.clientHeight;
    camera.getWorldDirection(dir);
    if (!on || !changed() || Math.abs(dir.x) <= 0.75 || !w || !h) return path.removeAttribute("d");
    pts ??= originalProfile(base, file);
    if (pts.length < 3) return path.removeAttribute("d");
    el.setAttribute("viewBox", `0 0 ${w} ${h}`);
    path.setAttribute("d", "M" + pts.map((p) => {
      v.set(p[0] / 1000, p[1] / 1000, p[2] / 1000).applyMatrix4(mesh.matrixWorld).project(camera);
      return `${(((v.x + 1) / 2) * w).toFixed(1)} ${(((1 - v.y) / 2) * h).toFixed(1)}`;
    }).join("L"));
  });
  return {
    get on() { return on; },
    set(next: boolean) { on = next; try { localStorage.setItem(KEY, next ? "1" : "0"); } catch { /* kept for this page only */ } viewer.render(); },
    dispose() { off(); el.remove(); },
  };
}
