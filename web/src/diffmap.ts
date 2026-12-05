// Difference map (F16, web/design/drafts/compare.html, #186): how far each point moved from before to after, in mm,
// as stepped bands on the head, no gradient, cut per fragment with a thin line at each step. Floors 0.1 / 0.5 / 1 /
// 1.5 / 2 mm; the top band is the one place the accent shows. Under 0.1 mm the head keeps a neutral tone. The size is the whole distance, so sideways moves show too.
import * as THREE from "three";
import { h } from "./dom";
import { darkInside } from "./look";
import { t } from "./strings";

// The draft's steps: --lav, two in-between tones of the draft, --lav-dark, --accent. The shader needs the values.
export const STEPS: readonly { mm: number; color: string }[] = [
  { mm: 0.1, color: "#C8D0DE" }, { mm: 0.5, color: "#A9B5CC" }, { mm: 1, color: "#7686A8" },
  { mm: 1.5, color: "#56658A" }, { mm: 2, color: "#E8472C" },
];
export const UNCHANGED = "#E7E7E4"; // --sage
const INK = "#121212"; // --ink, the thin line on each floor

/** How far each vertex moved, in mm. Length of `base` / 3 values. */
export function moveSizes(base: ArrayLike<number>, after: ArrayLike<number>, out: Float32Array = new Float32Array(base.length / 3)): Float32Array {
  for (let i = 0; i < out.length; i++) {
    const o = 3 * i;
    out[i] = Math.hypot(after[o] - base[o], after[o + 1] - base[o + 1], after[o + 2] - base[o + 2]);
  }
  return out;
}

/** The band a move falls in: the highest floor at or under it, 0 to 4, or -1 under the first floor. */
export function stepOf(mm: number): number {
  let k = -1;
  for (let i = 0; i < STEPS.length; i++) if (mm >= STEPS[i].mm - 1e-6) k = i;
  return k;
}

const vec3 = (hex: string) => `vec3(${new THREE.Color(hex).toArray().map((v) => v.toFixed(4)).join(", ")})`; // linear light

/**
 * GLSL that colors a fragment by the move `vD` (mm), interpolated across each triangle (#186): every floor blends
 * in over about a pixel, so the band edges are smooth curves, with a thin ink line on each floor.
 */
export function bandGlsl(): string {
  return `float w = max(fwidth(vD) * .8, 1e-4); vec3 band = ${vec3(UNCHANGED)}; float edge = 0.;
${STEPS.map((s) => `  { float k = smoothstep(${s.mm.toFixed(2)} - w, ${s.mm.toFixed(2)} + w, vD); band = mix(band, ${vec3(s.color)}, k);
    edge = max(edge, 1. - smoothstep(0., w * 1.6, abs(vD - ${s.mm.toFixed(2)}))); }`).join("\n")}
  diffuseColor.rgb = mix(band, ${vec3(INK)}, edge * .35);`;
}

/** The diff map's material: reads each vertex's move from the `dmm` attribute and cuts the bands per fragment. */
export function diffMaterial(): THREE.MeshStandardMaterial {
  const mat = darkInside(new THREE.MeshStandardMaterial({ metalness: 0, roughness: 0.8 }));
  const dark = mat.onBeforeCompile;
  mat.onBeforeCompile = (sh, r) => {
    dark.call(mat, sh, r);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float dmm; varying float vD;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvD = dmm;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vD;")
      .replace("#include <color_fragment>", `#include <color_fragment>\n${bandGlsl()}`);
  };
  mat.customProgramCacheKey = () => "diffmap";
  return mat;
}


const mmText = (v: number) => v.toLocaleString("tr-TR"); // the Turkish decimal comma, 0.6 → "0,6"
export const tickLabels = () => STEPS.map((s, i) => `${mmText(s.mm)}${i === STEPS.length - 1 ? "+" : ""}`); // "0,1" … "2+"

/** The legend: the five bands and their floors. */
export function legend(): HTMLElement {
  return h("div", { class: "legend", role: "group", "aria-label": t.diffLegend },
    h("span", { class: "title" }, t.diffLegend),
    h("div", { class: "steps-row", "aria-hidden": "true" }, ...STEPS.map((s) => h("span", { class: "sw", style: `background: ${s.color}` }))),
    h("div", { class: "ticks" }, ...tickLabels().map((s) => h("span", {}, s))));
}
