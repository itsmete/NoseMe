// Difference map (F16, web/design/drafts/compare.html): how far each point moved from before to after, in mm, as
// stepped bands on the head, no gradient. Floors 0.1 / 0.5 / 1 / 1.5 / 2 mm. Signed (MC, DECISIONS row 21): inward
// takes the draft's lavender steps, outward warm steps up to the accent, so a reduction never reads as an augmentation.
// Under 0.1 mm the head keeps a neutral tone. The size is the whole distance, so sideways moves show too; the sign
// comes from the unedited surface normal.
import * as THREE from "three";
import { h } from "./dom";
import { t } from "./strings";
import type { Tool } from "./types";

// Inward: --lav, the draft's in-between tones, --lav-dark and a deeper step. Outward: warm tints rising to --accent and
// --accent-dark. Vertex colors need the values.
export const STEPS: readonly { mm: number; color: string; out: string }[] = [
  { mm: 0.1, color: "#C8D0DE", out: "#F6CFC6" }, { mm: 0.5, color: "#A9B5CC", out: "#F0A493" },
  { mm: 1, color: "#7686A8", out: "#EC7860" }, { mm: 1.5, color: "#56658A", out: "#E8472C" },
  { mm: 2, color: "#36425E", out: "#A32913" },
];
export const UNCHANGED = "#E7E7E4"; // --sage

// three.js reads vertex colors as linear light; Color converts the sRGB hex once.
const lin = (hex: string) => new THREE.Color(hex).toArray() as [number, number, number];
const IN_RGB = STEPS.map((s) => lin(s.color));
const OUT_RGB = STEPS.map((s) => lin(s.out));
const BASE_RGB = lin(UNCHANGED);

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

/** One linear RGB triple for a signed move in mm: the band by size, the hue by sign. */
export function colorFor(mm: number): [number, number, number] {
  const k = stepOf(Math.abs(mm));
  return k < 0 ? BASE_RGB : (mm < 0 ? IN_RGB : OUT_RGB)[k];
}

/** The color array for viewer.setColors. Writes into `out` when given. */
export function diffColors(moves: ArrayLike<number>, out: Float32Array = new Float32Array(3 * moves.length)): Float32Array {
  for (let i = 0; i < moves.length; i++) out.set(colorFor(moves[i]), 3 * i);
  return out;
}

/** The nose: vertices with a weight of at least `min` in any tool (0.2 is the editor's region outline). */
export function noseMask(count: number, tools: Pick<Tool, "indices" | "weights">[], min = 0.2): Uint8Array {
  const mask = new Uint8Array(count);
  for (const tool of tools) tool.indices.forEach((v, j) => { if (tool.weights[j] >= min && v < count) mask[v] = 1; });
  return mask;
}

/** The largest move in mm, for the caption under the legend; with a nose mask, only outside the nose. */
export function largest(moves: ArrayLike<number>, nose?: Uint8Array): number {
  let m = 0;
  for (let i = 0; i < moves.length; i++) if (!nose?.[i]) m = Math.max(m, Math.abs(moves[i]));
  return m;
}

export const mmText = (v: number, digits?: number) => // the Turkish decimal comma, 0.6 → "0,6"; `digits` fixes the decimals
  v.toLocaleString("tr-TR", digits === undefined ? {} : { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const tickLabels = () => STEPS.map((s, i) => `${mmText(s.mm)}${i === STEPS.length - 1 ? "+" : ""}`); // "0,1" … "2+"

/** The legend: the five bands for outward and for inward, their floors, and the largest change outside the nose. */
export function legend(): { el: HTMLElement; setOutside(mm: number): void } {
  const outside = h("span", { class: "caption" });
  const row = (label: string, key: "out" | "color") => h("div", { class: "steps-row" }, h("span", { class: "tiny side" }, label),
    ...STEPS.map((s) => h("span", { class: "sw", "aria-hidden": "true", style: `background: ${s[key]}` })));
  const el = h("div", { class: "legend", role: "group", "aria-label": t.diffLegend },
    h("span", { class: "title" }, t.diffLegend),
    row(t.diffOutward, "out"), row(t.diffInward, "color"),
    h("div", { class: "ticks" }, ...tickLabels().map((s) => h("span", {}, s))),
    outside);
  return { el, setOutside: (mm) => { outside.textContent = t.diffOutside(mmText(mm, 1)); } };
}
