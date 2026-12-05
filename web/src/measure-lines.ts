// Measurement lines on the head while comparing (F15, #110, web/design/compare-measures.md "Lines on the head").
// An SVG over the canvas, redrawn on every frame the viewer draws. Each side gets its own head's lines, clipped
// to its pane or its part of the curtain. Before: dashed. After: solid. No accent color on lines.
import * as THREE from "three";
import { type CompareMode, layout, paneFov } from "./compare";
import { angleYZ, type Landmark, type LandmarksFile, pointsAt, type Points } from "./measure";
import { formatMeasure } from "./measure-panel";
import type { Vec3 } from "./types";
import type { Viewer } from "./viewer";

export type Facing = "profile" | "front";

/** Profile when the camera looks mostly along X (a side view); front for the front, three-quarter and below views. */
export function facing(dir: { x: number; y: number; z: number }): Facing {
  return Math.abs(dir.x) > Math.max(Math.abs(dir.y), Math.abs(dir.z)) ? "profile" : "front";
}

export interface Mark { id: string; path: Vec3[]; label: { at: Vec3; text: string } }

const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** The lines for one head: profile angles from the side, widths from the front. A missing point drops its line. */
export function marks(p: Points, f: Facing): Mark[] {
  const out: Mark[] = [];
  const add = (id: string, names: Landmark[], label: (pts: Vec3[]) => Mark["label"]) => {
    const pts = names.map((n) => p[n]);
    if (pts.every(Boolean)) out.push({ id, path: pts as Vec3[], label: label(pts as Vec3[]) });
  };
  const angle = ([a, v, b]: Vec3[]) => ({ at: v, text: formatMeasure(angleYZ(v, a, b), "deg") });
  const width = ([a, b]: Vec3[]) => ({ at: mid(a, b), text: formatMeasure(dist(a, b), "mm") });
  if (f === "profile") {
    add("nasofrontal", ["glabella", "nasion", "pronasale"], angle);
    add("nasolabial", ["columella", "subnasale", "labrale_superius"], angle);
  } else {
    add("alar", ["alar_left", "alar_right"], width);
    add("intercanthal", ["endocanthion_left", "endocanthion_right"], width);
  }
  return out;
}

const NS = "http://www.w3.org/2000/svg";
function svg(tag: string, attrs: Record<string, string | number>, ...kids: SVGElement[]): SVGElement {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  el.append(...kids);
  return el;
}

/**
 * The overlay. `heads` gives the unedited and the edited positions (mm) at draw time; `mesh` places mm in the
 * scene (both heads share its transform). Call `set` before the viewer redraws for a new mode or curtain.
 */
export function measureLines(viewer: Viewer, mesh: THREE.Object3D, landmarks: LandmarksFile, fovDeg: number,
  heads: () => { before: ArrayLike<number>; after: ArrayLike<number> }) {
  const el = svg("svg", { class: "lines", "aria-hidden": "true" });
  viewer.el.append(el);
  let mode: CompareMode = "single";
  let split = 0.5;
  let on = true;
  const cam = new THREE.PerspectiveCamera();
  const v = new THREE.Vector3();

  function draw(camera: THREE.PerspectiveCamera) {
    el.replaceChildren();
    const w = viewer.el.clientWidth, h = viewer.el.clientHeight;
    if (!on || mode === "single" || !w || !h) return;
    el.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const f = facing(camera.getWorldDirection(v));
    const mm = heads();
    for (const pass of layout(mode, w, h, split)) {
      cam.copy(camera);
      cam.aspect = pass.aspect;
      cam.fov = mode === "side" ? paneFov(fovDeg, pass.aspect) : fovDeg;
      cam.updateProjectionMatrix();
      const vp = pass.viewport;
      const xy = (p: Vec3) => {
        v.set(p[0] / 1000, p[1] / 1000, p[2] / 1000).applyMatrix4(mesh.matrixWorld).project(cam);
        return [vp.x + ((v.x + 1) / 2) * vp.w, h - vp.y - ((v.y + 1) / 2) * vp.h];
      };
      const s = pass.scissor; // GL rects count y from the bottom
      const pane = svg("svg", { class: pass.side, x: s.x, y: h - s.y - s.h, width: s.w, height: s.h,
        viewBox: `${s.x} ${h - s.y - s.h} ${s.w} ${s.h}`, overflow: "hidden" });
      for (const m of marks(pointsAt(landmarks, mm[pass.side]), f)) {
        const [lx, ly] = xy(m.label.at);
        pane.append(
          svg("polyline", { points: m.path.map((p) => xy(p).join(",")).join(" ") }),
          svg("text", { x: lx + 6, y: ly - 6 }));
        pane.lastChild!.textContent = m.label.text;
      }
      el.append(pane);
    }
  }
  const off = viewer.onFrame(draw);

  return {
    el,
    /** The compare mode and curtain line the viewer is about to draw. */
    set(nextMode: CompareMode, nextSplit: number) { mode = nextMode; split = nextSplit; },
    show(next: boolean) { on = next; viewer.render(); },
    dispose() { off(); el.remove(); },
  };
}
