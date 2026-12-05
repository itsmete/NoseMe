// Difference map (F16, web/design/drafts/compare.html, #186): how far each point moved from before to after, in mm,
// as stepped bands on the head, cut per fragment with a thin line at each step. Floors 0.1 / 0.5 / 1 / 1.5 / 2 mm.
// Signed (DECISIONS row 21): lavender inward, warm up to the accent outward; under 0.1 mm the head keeps a neutral
// tone. The size is the whole distance, so sideways moves show too; the sign comes from the unedited surface normal.
import * as THREE from "three";
import { h } from "./dom";
import { darkInside } from "./look";
import { t } from "./strings";

// Inward: --lav, the draft's in-between tones, --lav-dark and a deeper step. Outward: warm tints rising to --accent and
// --accent-dark. The shader needs the values.
export const STEPS: readonly { mm: number; color: string; out: string }[] = [
  { mm: 0.1, color: "#C8D0DE", out: "#F6CFC6" }, { mm: 0.5, color: "#A9B5CC", out: "#F0A493" },
  { mm: 1, color: "#7686A8", out: "#EC7860" }, { mm: 1.5, color: "#56658A", out: "#E8472C" },
  { mm: 2, color: "#36425E", out: "#A32913" },
];
export const UNCHANGED = "#E7E7E4"; // --sage
const INK = "#121212"; // --ink, the thin line on each floor

/** Signed move per vertex in mm: + outward along the base normal, - inward. Length of `base` / 3 values. */
export function signedMove(base: ArrayLike<number>, after: ArrayLike<number>, normals: ArrayLike<number>,
  out: Float32Array = new Float32Array(base.length / 3)): Float32Array {
  for (let i = 0; i < out.length; i++) {
    const o = 3 * i;
    const dx = after[o] - base[o], dy = after[o + 1] - base[o + 1], dz = after[o + 2] - base[o + 2];
    const d = Math.hypot(dx, dy, dz);
    out[i] = dx * normals[o] + dy * normals[o + 1] + dz * normals[o + 2] < 0 ? -d : d;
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
 * GLSL that colors a fragment by the signed move `vD` (mm), interpolated across each triangle (#186): the size picks
 * the band, every floor blends in over about a pixel so the band edges are smooth curves, with a thin ink line on
 * each floor; the sign picks the hue. Both hues start from the neutral tone, so the switch at 0 leaves no seam.
 */
export function bandGlsl(): string {
  const f = (mm: number) => mm.toFixed(2);
  return `float a = abs(vD), w = max(fwidth(a) * .8, 1e-4), edge = 0.; vec3 bIn = ${vec3(UNCHANGED)}, bOut = bIn;
${STEPS.map((s) => `  { float k = smoothstep(${f(s.mm)} - w, ${f(s.mm)} + w, a); bIn = mix(bIn, ${vec3(s.color)}, k); bOut = mix(bOut, ${vec3(s.out)}, k);
    edge = max(edge, 1. - smoothstep(0., w * 1.6, abs(a - ${f(s.mm)}))); }`).join("\n")}
  vec3 band = vD < 0. ? bIn : bOut;
  diffuseColor.rgb = mix(band, ${vec3(INK)}, edge * .35);`;
}

/** The diff map's material: reads each vertex's signed move from the `dmm` attribute and cuts the bands per fragment. */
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

/** The legend: the five bands for outward and for inward, and their floors. */
export function legend(): HTMLElement {
  const row = (label: string, key: "out" | "color") => h("div", { class: "steps-row" }, h("span", { class: "tiny side" }, label),
    ...STEPS.map((s) => h("span", { class: "sw", "aria-hidden": "true", style: `background: ${s[key]}` })));
  return h("div", { class: "legend", role: "group", "aria-label": t.diffLegend },
    h("span", { class: "title" }, t.diffLegend),
    row(t.diffOutward, "out"), row(t.diffInward, "color"),
    h("div", { class: "ticks" }, ...tickLabels().map((s) => h("span", {}, s))));
}
