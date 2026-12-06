// Measurement lines on the head while comparing (F15, #110, web/design/compare-measures.md "Lines on the head").
// An SVG over the canvas, redrawn on every frame the viewer draws. Each side gets its own head's lines, clipped
// to its pane or its part of the curtain. Before: dashed. After: solid. No accent color on lines.
import * as THREE from "three";
import { type CompareMode, layout, paneFov } from "./compare";
import { type Landmark, type LandmarksFile, MEASURES, type MeasureId, pointsAt, type Points } from "./measure";
import { formatMeasure } from "./measure-panel";
import type { Vec3 } from "./types";
import type { Viewer } from "./viewer";

export type Facing = "profile" | "front";

/** Profile when the camera looks mostly along X (a side view); front for the front, three-quarter and below views. */
export function facing(dir: { x: number; y: number; z: number }): Facing {
  return Math.abs(dir.x) > Math.max(Math.abs(dir.y), Math.abs(dir.z)) ? "profile" : "front";
}

/** A measure's lines. `kind`: "line" for the default lines, "balance" for the dashed E-line and zero meridian. */
/** `open`: a profile angle; its label sits in the angle's opening, `open` px below the vertex (#230). */
export interface Mark { id: string; paths: Vec3[][]; label: { at: Vec3; text: string; open?: number }; kind: "line" | "balance" }

const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const along = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** Which marks a panel row lights up. */
export const FOCUS: Record<MeasureId | "dorsum", string[]> = {
  dorsum: ["dorsum"],
  nasofrontal: ["nasofrontal"], nasolabial: ["nasolabial"], nasofacial: ["nasofacial"], nasomental: ["nasomental"],
  goode: ["goode"], eline: ["eline"], chin: ["chin"], alarIntercanthal: ["alar", "intercanthal"],
};

/**
 * The lines for one head. From the side: the two angles, the other profile measures only when their row is in
 * focus, and the E-line and zero meridian with "Profil dengesi". From the front: the two widths. With a focus,
 * only that measure's lines. A missing point drops its line.
 */
export function marks(p: Points, f: Facing, focus: MeasureId | "dorsum" | null = null, balance = false): Mark[] {
  const out: Mark[] = [];
  const value = (id: MeasureId) => {
    const m = MEASURES.find((x) => x.id === id)!;
    const v = m.value(p);
    return v === null ? "" : formatMeasure(v, m.unit);
  };
  const add = (id: string, names: Landmark[], draw: (q: Vec3[]) => Omit<Mark, "id" | "kind">, kind: Mark["kind"] = "line") => {
    const q = names.map((n) => p[n]);
    if (q.every(Boolean)) out.push({ id, kind, ...draw(q as Vec3[]) });
  };
  const angle = (id: MeasureId, open?: number) => ([a, v, b]: Vec3[]) => ({ paths: [[a, v, b]], label: { at: v, text: value(id), open } });
  // At `alar_right` when picked as the ratio row (#394 review): one label for the pair, not each width's own.
  const width = (atEnd = false) => ([a, b]: Vec3[]) => ({ paths: [[a, b]], label: { at: atEnd ? b : mid(a, b), text: formatMeasure(dist(a, b), "mm") } });
  const extra = (id: MeasureId) => focus === id || (balance && (id === "eline" || id === "chin"));
  if (f === "profile") {
    // The dorsal line (Ölçümler row, design #394): nasion to tip; its label is the rise, given by the editor.
    if (focus === "dorsum") add("dorsum", ["nasion", "pronasale"], ([n, t]) => ({ paths: [[n, t]], label: { at: mid(n, t), text: "" } }));
    add("nasofrontal", ["glabella", "nasion", "pronasale"], angle("nasofrontal", -8));
    add("nasolabial", ["columella", "subnasale", "labrale_superius"], angle("nasolabial", 16));
    if (extra("nasofacial")) add("nasofacial", ["glabella", "pogonion", "nasion", "pronasale"], ([g, pg, n, t]) =>
      ({ paths: [[g, pg], [n, t]], label: { at: t, text: value("nasofacial") } }));
    if (extra("nasomental")) add("nasomental", ["nasion", "pronasale", "pogonion"], angle("nasomental"));
    if (extra("goode")) add("goode", ["nasion", "pronasale"], ([n, t]) => ({ paths: [[n, t]], label: { at: mid(n, t), text: value("goode") } }));
    if (extra("eline")) add("eline", ["pronasale", "pogonion", "labrale_superius"], ([t, pg, lip]) =>
      ({ paths: [[along(t, pg, -0.15), along(t, pg, 1.15)]], label: { at: lip, text: value("eline") } }), "balance");
    if (extra("chin")) add("chin", ["nasion", "pogonion"], ([n, pg]) => { // the zero meridian: straight down from nasion
      const foot: Vec3 = [pg[0], pg[1], n[2]];
      return { paths: [[n, foot], [foot, pg]], label: { at: pg, text: value("chin") } };
    }, "balance");
  } else {
    add("alar", ["alar_left", "alar_right"], width(focus === "alarIntercanthal"));
    add("intercanthal", ["endocanthion_left", "endocanthion_right"], width());
  }
  return focus ? out.filter((m) => FOCUS[focus].includes(m.id)) : out;
}

/**
 * Where a label goes from its point on screen: up and right as before, or for a profile angle in the angle's opening,
 * in front of the face (12 px toward it, anchored at its end on the mirrored side), as in the #230 draft.
 */
export function labelAt(x: number, y: number, open: number | undefined, flip: number): Record<string, string | number> {
  if (open === undefined) return { x: x + 6, y: y - 6 };
  return flip < 0 ? { x: x - 12, y: y + open, "text-anchor": "end" } : { x: x + 12, y: y + open };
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
  heads: () => { before: ArrayLike<number>; after: ArrayLike<number> },
  pickedText: (markId: string) => string = () => "") {
  const el = svg("svg", { class: "lines", "aria-hidden": "true" });
  viewer.el.append(el);
  let mode: CompareMode = "single";
  let split = 0.5;
  let on = true;
  let focus: MeasureId | null = null;
  let pick: MeasureId | "dorsum" | null = null; // an Ölçümler row while editing: its lines on the edited head
  let balance = false;
  const cam = new THREE.PerspectiveCamera();
  const v = new THREE.Vector3();

  function draw(camera: THREE.PerspectiveCamera) {
    el.replaceChildren();
    const w = viewer.el.clientWidth, h = viewer.el.clientHeight;
    if (mode === "single" ? !pick : !on && !focus && !balance) return;
    if (!w || !h) return;
    const shown = mode === "single" ? pick : focus;
    el.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const f = facing(camera.getWorldDirection(v));
    const flip = camera.position.x > viewer.controls.target.x ? -1 : 1; // which way the face looks on screen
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
      const all = marks(pointsAt(landmarks, mm[pass.side]), f, shown, mode === "single" ? false : balance);
      for (const m of on || shown ? all : all.filter((x) => x.kind === "balance")) {
        const [lx, ly] = xy(m.label.at);
        const g = svg("g", { class: `${m.kind}${shown ? " focus" : ""}${m.id === "dorsum" ? " soft" : ""}` },
          ...m.paths.map((path) => svg("polyline", { points: path.map((p) => xy(p).join(",")).join(" ") })),
          svg("text", labelAt(lx, ly, m.label.open, flip)));
        // The row's own value while editing (picked), not the compare marks' label (#394 review): they can disagree.
        g.lastChild!.textContent = mode === "single" && pick ? pickedText(m.id) : m.label.text;
        pane.append(g);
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
    /** Only this measure's lines, thicker (a hovered or tapped panel row), or all again with null. */
    focus(id: MeasureId | null) { focus = id; viewer.render(); },
    /** While editing: one Ölçümler row's lines and value on the edited head, or none with null (design #394). */
    pick(id: MeasureId | "dorsum" | null) { pick = id; viewer.render(); },
    /** "Profil dengesi": the E-line and the zero meridian, dashed. */
    balance(next: boolean) { balance = next; viewer.render(); },
    dispose() { off(); el.remove(); },
  };
}
