// Difference map (F16, web/design/drafts/compare.html): how far each point moved from before to after, in mm, as
// stepped bands on the head, no gradient. Floors 0.1 / 0.5 / 1 / 1.5 / 2 mm; the top band is the one place the
// accent shows. Under 0.1 mm the head keeps a neutral tone. The size is the whole distance, so sideways moves show too.
import * as THREE from "three";
import { h } from "./dom";
import { t } from "./strings";
import type { Tool } from "./types";

// The draft's steps: --lav, two in-between tones of the draft, --lav-dark, --accent. Vertex colors need the values.
export const STEPS: readonly { mm: number; color: string }[] = [
  { mm: 0.1, color: "#C8D0DE" }, { mm: 0.5, color: "#A9B5CC" }, { mm: 1, color: "#7686A8" },
  { mm: 1.5, color: "#56658A" }, { mm: 2, color: "#E8472C" },
];
export const UNCHANGED = "#E7E7E4"; // --sage

// three.js reads vertex colors as linear light; Color converts the sRGB hex once.
const lin = (hex: string) => new THREE.Color(hex).toArray() as [number, number, number];
const STEP_RGB = STEPS.map((s) => lin(s.color));
const BASE_RGB = lin(UNCHANGED);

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

/** One linear RGB triple for a move in mm. */
export function colorFor(mm: number): [number, number, number] {
  const k = stepOf(mm);
  return k < 0 ? BASE_RGB : STEP_RGB[k];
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

/** The legend: the five bands, their floors, and the largest change outside the nose as a caption. */
export function legend(): { el: HTMLElement; setOutside(mm: number): void } {
  const outside = h("span", { class: "caption" });
  const el = h("div", { class: "legend", role: "group", "aria-label": t.diffLegend },
    h("span", { class: "title" }, t.diffLegend),
    h("div", { class: "steps-row", "aria-hidden": "true" }, ...STEPS.map((s) => h("span", { class: "sw", style: `background: ${s.color}` }))),
    h("div", { class: "ticks" }, ...tickLabels().map((s) => h("span", {}, s))),
    outside);
  return { el, setOutside: (mm) => { outside.textContent = t.diffOutside(mmText(mm, 1)); } };
}
