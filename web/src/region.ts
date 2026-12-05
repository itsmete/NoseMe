// A tool's region on the head in the editor (MC's notes on the tool-panel draft, #186): diagonal hatching in the
// accent at 25 % where the tool moves the skin, and its outline at weight 0.2, 2.2 px. The hatch is drawn in the skin
// shader so it stays crisp; the outline is an SVG overlay redrawn with every frame. Weights come from tools.json.
import * as THREE from "three";
import type { Tool } from "./types";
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
  el.append(path);
  viewer.el.append(el);
  let edges: [number, number, number][][] = [];
  const p = new THREE.Vector3(), q = new THREE.Vector3(), n = new THREE.Vector3(), eye = new THREE.Vector3();
  const off = viewer.onFrame((camera) => {
    if (!edges.length) return path.removeAttribute("d");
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
      viewer.render();
    },
    dispose() { off(); el.remove(); },
  };
}
