// Difference map (F16, web/design/drafts/compare.html): how far each point moved from before to after, in mm, as
// stepped bands on the head, no gradient. Floors 0.1 / 0.5 / 1 / 1.5 / 2 mm; signed (DECISIONS row 21): lavender inward,
// warm up to the accent outward. Under 0.1 mm the skin shows as it is. The size is the whole distance, so sideways moves
// show too; the sign comes from the unedited surface normal. The bands lie on the textured skin (#216).
import * as THREE from "three";
import { h } from "./dom";
import { darkInside } from "./look";
import { t } from "./strings";

// The draft's scales (#216). Inward: --lav, two in-between tones, --lav-dark and a deeper step. Outward: warm tints
// rising to --accent and --accent-dark. The shader needs the values.
export const STEPS: readonly { mm: number; color: string; out: string }[] = [
  { mm: 0.1, color: "#C8D0DE", out: "#F3DCCF" }, { mm: 0.5, color: "#A9B5CC", out: "#ECB89F" },
  { mm: 1, color: "#7686A8", out: "#E58A68" }, { mm: 1.5, color: "#56658A", out: "#E8472C" },
  { mm: 2, color: "#36405A", out: "#A32913" },
];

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
 * GLSL after the base color: the band of the signed move `vD` (mm), interpolated across each triangle. The size picks
 * the band, each floor blends in over about a pixel (smooth curved edges) with a thin line on it; the sign picks the
 * scale. Under 0.1 mm `dOn` is 0 and the skin stays as it is.
 */
export function bandGlsl(): string {
  const f = (mm: number) => mm.toFixed(2);
  return `float a = abs(vD), w = max(fwidth(a) * .8, 1e-4), side = step(0., vD); dBand = vec3(0.); dOn = 0.; dEdge = 0.;
${STEPS.map((s) => `  { float k = smoothstep(${f(s.mm)} - w, ${f(s.mm)} + w, a); dBand = mix(dBand, mix(${vec3(s.color)}, ${vec3(s.out)}, side), k); dOn = max(dOn, k);
    dEdge = max(dEdge, 1. - smoothstep(0., w * 1.6, abs(a - ${f(s.mm)}))); }`).join("\n")}`;
}

/** GLSL after the light: the band color keeps only the light's shading, at 92 %, so the steps read as in the legend. */
export const LIT_GLSL = `float l = dot(outgoingLight, vec3(.2126, .7152, .0722));
  outgoingLight = mix(outgoingLight, dBand * clamp(.55 + 1.1 * l, .55, 1.15), .92 * dOn);
  outgoingLight = mix(outgoingLight, vec3(.02), dEdge * .35);`;

/**
 * The diff map's material: a copy of the skin material (texture, sheen, dark mouth), reading each vertex's signed move
 * from the `dmm` attribute and laying the bands on the lit skin.
 */
export function diffMaterial(skin: THREE.Material): THREE.Material {
  const mat = darkInside(skin.clone());
  const dark = mat.onBeforeCompile;
  mat.onBeforeCompile = (sh, r) => {
    dark.call(mat, sh, r);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float dmm; varying float vD;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvD = dmm;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vD; vec3 dBand; float dOn, dEdge;")
      .replace("#include <color_fragment>", `#include <color_fragment>\n${bandGlsl()}`)
      .replace("#include <opaque_fragment>", `${LIT_GLSL}\n#include <opaque_fragment>`);
  };
  mat.customProgramCacheKey = () => "diffmap";
  return mat;
}

const mmText = (v: number) => v.toLocaleString("tr-TR"); // the Turkish decimal comma, 0.6 → "0,6"
export const tickLabels = () => STEPS.map((s, i) => `${mmText(s.mm)}${i === STEPS.length - 1 ? "+" : ""}`); // "0,1" … "2+"

/** The mirrored scale (#216): inward reads from 2+ down to 0,1, outward from 0,1 up to 2+; they meet at 0,1. */
export function legendSides() {
  const ends = (k: number[]) => k.map((i) => tickLabels()[i]!);
  return [
    { cls: "in", name: t.diffIn, colors: STEPS.map((s) => s.color).reverse(), ticks: ends([4, 2, 0]) },
    { cls: "out", name: t.diffOut, colors: STEPS.map((s) => s.out), ticks: ends([0, 2, 4]) },
  ] as const;
}

const chevron = (d: string) => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 12 12");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = `<path d="${d}"/>`; // fixed markup from this file
  return svg;
};

/** The legend: one mirrored row, "‹ İçeri" on the cool side and "Dışarı ›" on the warm side, 26 px swatches. */
export function legend(): HTMLElement {
  const [inn, out] = legendSides();
  const side = (s: ReturnType<typeof legendSides>[number], name: (Node | string)[]) => h("div", { class: `side ${s.cls}` },
    h("span", { class: "side-name" }, ...name),
    h("div", { class: "steps-row" }, ...s.colors.map((c) => h("span", { class: "sw", "aria-hidden": "true", style: `background: ${c}` }))),
    h("div", { class: "ticks" }, ...s.ticks.map((x) => h("span", {}, x))));
  return h("div", { class: "legend", role: "group", "aria-label": t.diffLegend },
    h("span", { class: "title" }, t.diffLegend),
    h("div", { class: "scale" }, side(inn, [chevron("M8 2.5L4.5 6 8 9.5"), inn.name]), side(out, [out.name, chevron("M4 2.5L7.5 6 4 9.5")])));
}
