// A tool's region on the head in the editor (MC's notes on the tool-panel draft, #186): diagonal hatching in the
// accent at 25 % where the tool moves the skin, and its outline at weight 0.2, 2.2 px. The hatch is drawn in the skin
// shader so it stays crisp; the outline is an SVG overlay redrawn with every frame. Weights come from tools.json.
import * as THREE from "three";
import type { End } from "./tool-row";
import type { Tool, Vec3 } from "./types";
import type { Viewer } from "./viewer";

/** The outline's weight (ML_INTERFACE section 5: the region boundary is where the weight passes 0.2). */
export const EDGE = 0.2;

/** Each vertex's weight in a tool, 0 where it is not listed. */
export function fullWeights(count: number, tool: Pick<Tool, "indices" | "weights">): Float32Array {
  const w = new Float32Array(count);
  tool.indices.forEach((v, j) => { if (v < count) w[v] = tool.weights[j]!; });
  return w;
}

/** How much hatch each vertex gets: none under 0.15, full from 0.25, so the hatch fades in round the outline. */
export function hatchAmount(full: Float32Array): Float32Array {
  return full.map((w) => Math.min(1, Math.max(0, (w - 0.15) / 0.1)));
}

/** The outline: for each face the weight crosses `edge` in, its two crossings as [a, b, s] (point = a + s·(b − a)). */
export function contour(full: ArrayLike<number>, index: ArrayLike<number>, edge = EDGE): [number, number, number][][] {
  const out: [number, number, number][][] = [];
  for (let f = 0; f < index.length; f += 3) {
    const pts: [number, number, number][] = [];
    for (let e = 0; e < 3; e++) {
      const a = index[f + e]!, b = index[f + ((e + 1) % 3)]!;
      if ((full[a]! > edge) === (full[b]! > edge)) continue;
      pts.push([a, b, (edge - full[a]!) / (full[b]! - full[a]!)]);
    }
    if (pts.length === 2) out.push(pts);
  }
  return out;
}

/** The accent at 25 % in stripes 7 px apart, after the skin's own color (the draft's hatch, HATCH_A .25). */
export const HATCH_GLSL = `float hv = (gl_FragCoord.x + gl_FragCoord.y) / uHatch, hw = fwidth(hv);
  float stripe = 1. - smoothstep(.22 - hw, .22 + hw, abs(fract(hv) - .5));
  if (gl_FrontFacing) gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(.91, .278, .173), vSel * stripe * .25);`;

/** Adds the hatch to a material, keeping what its own onBeforeCompile does (the dark mouth). */
export function withHatch<M extends THREE.Material>(mat: M, pixelRatio: number): M {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (sh, r) => {
    prev.call(mat, sh, r);
    sh.uniforms.uHatch = { value: 7 * pixelRatio };
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float sel; varying float vSel;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvSel = sel;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vSel; uniform float uHatch;")
      .replace("#include <dithering_fragment>", `#include <dithering_fragment>\n${HATCH_GLSL}`);
  };
  mat.customProgramCacheKey = () => "hatch";
  mat.needsUpdate = true;
  return mat;
}

/** A direction arrow of a tool (the draft's arrowHalves): straight along `u` from `at`, or an arc about `axis`
 *  through `center`. `normal` is the skin's, so an arrow on skin turned away is not drawn. Mesh units. */
export type Arrow = { at: Vec3; normal: Vec3 } & ({ u: Vec3 } | { center: Vec3; axis: Vec3 });

const add = (a: Vec3, b: Vec3, k = 1): Vec3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** The arrows of a tool from tools.json, over its core (weight over .6): one along the mean move, or one per side
 *  when the two sides move apart (width tools), or an arc for a rotation. */
export function arrowSpecs(pos: ArrayLike<number>, normals: ArrayLike<number>, tool: Tool, mm = 0.001): Arrow[] {
  const side = mm; // 1 mm off the midline counts as a side
  const sum = (pick: (x: number) => boolean) => {
    let w = 0, at: Vec3 = [0, 0, 0], u: Vec3 = [0, 0, 0], n: Vec3 = [0, 0, 0];
    tool.indices.forEach((v, j) => {
      const k = tool.weights[j]!, p: Vec3 = [pos[3 * v]!, pos[3 * v + 1]!, pos[3 * v + 2]!];
      if (k < 0.6 || !pick(p[0])) return;
      w += k; at = add(at, p, k); n = add(n, [normals[3 * v]!, normals[3 * v + 1]!, normals[3 * v + 2]!], k);
      if (tool.vectors) u = add(u, tool.vectors[j]!, k);
    });
    return w ? { at: [at[0] / w, at[1] / w, at[2] / w] as Vec3, u, normal: unit(n) } : null;
  };
  const all = sum(() => true);
  if (!all) return [];
  if (tool.kind === "rotate") return [{ at: all.at, normal: all.normal, center: tool.pivot!.map((c) => c * mm) as Vec3, axis: unit(tool.axis!) }];
  const l = sum((x) => x < -side), r = sum((x) => x > side);
  if (l && r && Math.sign(l.u[0]) !== Math.sign(r.u[0]) && Math.abs(unit(l.u)[0]) > 0.5) {
    return [l, r].map((s) => ({ at: add(s.at, unit(s.u), OFF * mm), normal: s.normal, u: unit(s.u) }));
  }
  // Off the skin, as the draft anchors them (head3d.js: 15 mm out along the move), so the − half stays in front of the nose.
  return Math.hypot(...all.u) ? [{ at: add(all.at, unit(all.u), OFF * mm), normal: all.normal, u: unit(all.u) }] : [];
}

/** How far a straight arrow's anchor floats off the skin along its move, in mm (the draft's 15). */
export const OFF = 15;

/** Which arrow is dimmed: the end the pointer is on keeps its arrow ink; otherwise the one against the value's sign. */
export function dimmed(value: number, end: End | null): { pos: boolean; neg: boolean } {
  return end ? { pos: end !== "pos", neg: end !== "neg" } : { pos: value < 0, neg: value > 0 };
}

/** A press on an arrow (design #394): `start` once, `step` at once and every 90 ms after 380 ms while held, `end` on
 *  release. The editor makes the whole press one undo step. */
export interface ArrowPress { start(): void; step(end: End): void; end(): void }

/** The region of one tool on the editor's head: `show(tool)` hatches and outlines it, `show(null)` clears it. */
export function toolRegion(viewer: Viewer, mesh: THREE.Mesh) {
  const geo = mesh.geometry as THREE.BufferGeometry;
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const index = geo.index?.array ?? Uint32Array.from({ length: pos.count }, (_, i) => i);
  const sel = new THREE.BufferAttribute(new Float32Array(pos.count), 1);
  geo.setAttribute("sel", sel);
  withHatch([mesh.material].flat()[0]!, viewer.renderer.getPixelRatio());
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("class", "region");
  el.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  const arrowPath = (cls: string) => { const a = document.createElementNS("http://www.w3.org/2000/svg", "path"); a.setAttribute("class", cls); return a; };
  const neg = arrowPath("arrow"), posArrow = arrowPath("arrow");
  // A wide, unseen stroke under each arrow takes the press (26 px), so a 4 px arrow is easy to hit (design #394).
  const hitNeg = arrowPath("hit"), hitPos = arrowPath("hit");
  hitNeg.dataset.hit = "neg"; hitPos.dataset.hit = "pos";
  el.append(path, hitNeg, neg, hitPos, posArrow);
  let press: ArrowPress | null = null, held: SVGPathElement | null = null, repeat = 0;
  const release = () => {
    if (!held) return;
    clearTimeout(repeat);
    held.classList.remove("down");
    held = null;
    press?.end();
  };
  el.addEventListener("pointerdown", (e) => {
    const hit = (e.target as Element).closest?.("[data-hit]") as SVGPathElement | null;
    if (!hit || !press || e.button) return;
    e.preventDefault();
    e.stopPropagation(); // the head does not turn
    const end = hit.dataset.hit as End;
    held = hit;
    hit.classList.add("down");
    press.start();
    press.step(end);
    const again = () => { if (held !== hit) return; press?.step(end); repeat = window.setTimeout(again, 90); };
    repeat = window.setTimeout(again, 380);
  });
  addEventListener("pointerup", release);
  addEventListener("pointercancel", release);
  addEventListener("blur", release);
  let arrows: Arrow[] = [];
  viewer.el.append(el);
  let edges: [number, number, number][][] = [];
  const p = new THREE.Vector3(), q = new THREE.Vector3(), n = new THREE.Vector3(), eye = new THREE.Vector3();
  const off = viewer.onFrame((camera) => {
    // Nothing shown: the outline and the arrows both go, or the last arrows stay on screen (QA, 6 Dec).
    if (!edges.length) { for (const e of [path, posArrow, neg, hitPos, hitNeg]) e.removeAttribute("d"); return; }
    const w = viewer.el.clientWidth, h = viewer.el.clientHeight, normals = geo.getAttribute("normal");
    const at = ([a, b, s]: [number, number, number]) => {
      p.fromBufferAttribute(pos, a);
      q.fromBufferAttribute(pos, b);
      return p.lerp(q, s).applyMatrix4(mesh.matrixWorld);
    };
    let d = "";
    for (const [e0, e1] of edges) {
      // Only the part of the outline on skin that faces the camera, as in the draft.
      n.fromBufferAttribute(normals, e0![0]).transformDirection(mesh.matrixWorld);
      const a = at(e0!).clone();
      if (n.dot(eye.copy(camera.position).sub(a).normalize()) < -0.15) continue;
      const b = at(e1!);
      const sa = a.project(camera), xa = ((sa.x + 1) / 2) * w, ya = ((1 - sa.y) / 2) * h;
      const sb = b.project(camera), xb = ((sb.x + 1) / 2) * w, yb = ((1 - sb.y) / 2) * h;
      d += `M${xa.toFixed(1)} ${ya.toFixed(1)}L${xb.toFixed(1)} ${yb.toFixed(1)}`;
    }
    path.setAttribute("d", d);
    // The two arrows (the draft's drawOverlay): 1,2 to 9 mm out from the core, or a 0,07 to 0,45 rad arc beyond it.
    const M = 0.001, px = (v: Vec3) => { const s = new THREE.Vector3(...v).applyMatrix4(mesh.matrixWorld).project(camera); return [((s.x + 1) / 2) * w, ((1 - s.y) / 2) * h]; };
    const line = (pts: number[][]) => {
      const [ax, ay] = pts[pts.length - 2]!, [bx, by] = pts[pts.length - 1]!, len = Math.hypot(bx! - ax!, by! - ay!);
      if (len < 0.5) return "";
      const ux = (bx! - ax!) / len, uy = (by! - ay!) / len, hx = bx! - ux * 10, hy = by! - uy * 10;
      return "M" + pts.map((q) => `${q[0]!.toFixed(1)} ${q[1]!.toFixed(1)}`).join(" L")
        + ` M${(hx - uy * 6.5).toFixed(1)} ${(hy + ux * 6.5).toFixed(1)} L${bx!.toFixed(1)} ${by!.toFixed(1)} L${(hx + uy * 6.5).toFixed(1)} ${(hy - ux * 6.5).toFixed(1)}`;
    };
    let dp = "", dn = "";
    for (const a of arrows) {
      const at = new THREE.Vector3(...a.at).applyMatrix4(mesh.matrixWorld), nn = new THREE.Vector3(...a.normal).transformDirection(mesh.matrixWorld);
      if (nn.dot(eye.copy(camera.position).sub(at).normalize()) < -0.4) continue; // its side of the nose faces away
      if ("u" in a) {
        const end = (s: number) => px(add(a.at, a.u, s * M)), p0 = end(1.2), p1 = end(9);
        if (Math.hypot(p1[0]! - p0[0]!, p1[1]! - p0[1]!) < 6) continue; // pointing at the camera
        dp += line([p0, p1]); dn += line([end(-1.2), end(-9)]);
      } else {
        const r0 = add(a.at, a.center, -1), e1 = unit(add(r0, a.axis, -(r0[0] * a.axis[0] + r0[1] * a.axis[1] + r0[2] * a.axis[2])));
        const e2 = unit([a.axis[1] * e1[2] - a.axis[2] * e1[1], a.axis[2] * e1[0] - a.axis[0] * e1[2], a.axis[0] * e1[1] - a.axis[1] * e1[0]]);
        const r = Math.hypot(...r0) + 10 * M, at2 = (t: number) => px(add(add(a.center, e1, r * Math.cos(t)), e2, r * Math.sin(t)));
        const sweep = (f: number, to: number) => Array.from({ length: 9 }, (_, k) => at2(f + ((to - f) * k) / 8));
        dp += line(sweep(0.07, 0.45)); dn += line(sweep(-0.07, -0.45));
      }
    }
    posArrow.setAttribute("d", dp); neg.setAttribute("d", dn);
    hitPos.setAttribute("d", dp); hitNeg.setAttribute("d", dn);
  });
  let shown: string | null = null;
  return {
    show(tool: Tool | null) {
      if ((tool?.id ?? null) === shown) return;
      shown = tool?.id ?? null;
      const full = tool ? fullWeights(pos.count, tool) : null;
      (sel.array as Float32Array).set(full ? hatchAmount(full) : new Float32Array(pos.count));
      sel.needsUpdate = true;
      edges = full ? contour(full, index) : [];
      arrows = tool ? arrowSpecs(pos.array, geo.getAttribute("normal").array, tool) : [];
      viewer.render();
    },
    /** The value and the step button under the pointer, for the arrows' ink. */
    mark(value: number, end: End | null) {
      const dim = dimmed(value, end);
      posArrow.classList.toggle("dim", dim.pos);
      neg.classList.toggle("dim", dim.neg);
    },
    /** What a press on an arrow does; the region only reports it. */
    onPress(p: ArrowPress) { press = p; },
    dispose() { release(); off(); el.remove(); removeEventListener("pointerup", release); removeEventListener("pointercancel", release); removeEventListener("blur", release); },
  };
}
