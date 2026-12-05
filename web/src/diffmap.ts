// Difference map (F16): how far each point moved from before to after, in mm, as a color on the head.
// Diverging scale: blue = moved inward, gray = unchanged, red = moved outward, full color at ±SCALE_MM.
// The sign comes from the unedited surface normal; the size is the whole distance, so sideways moves show too.
import * as THREE from "three";
import { h } from "./dom";
import { t } from "./strings";

export const SCALE_MM = 4; // the largest core tool step is 4 mm (docs/ML_INTERFACE.md section 4)
// Validated with the dataviz palette checker (CVD and contrast pass): blue 550, neutral gray, red.
export const INWARD = "#1b64be";
export const NEUTRAL = "#efefef";
export const OUTWARD = "#d33435";

// three.js reads vertex colors as linear light; Color converts the sRGB hex once.
const lin = (hex: string) => new THREE.Color(hex).toArray() as [number, number, number];
const IN = lin(INWARD);
const MID = lin(NEUTRAL);
const OUT = lin(OUTWARD);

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

/** One linear RGB triple for a signed move in mm. */
export function colorFor(mm: number): [number, number, number] {
  const f = Math.max(-1, Math.min(1, mm / SCALE_MM));
  const pole = f < 0 ? IN : OUT;
  const a = Math.abs(f);
  return [MID[0] + (pole[0] - MID[0]) * a, MID[1] + (pole[1] - MID[1]) * a, MID[2] + (pole[2] - MID[2]) * a];
}

/** The color array for viewer.setColors. Writes into `out` when given. */
export function diffColors(moves: ArrayLike<number>, out: Float32Array = new Float32Array(3 * moves.length)): Float32Array {
  for (let i = 0; i < moves.length; i++) out.set(colorFor(moves[i]), 3 * i);
  return out;
}

/** The largest move in mm, for the number under the legend. */
export function largest(moves: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < moves.length; i++) m = Math.max(m, Math.abs(moves[i]));
  return m;
}

/** The legend: the scale bar with its ends and middle, and a line for the largest move. */
export function legend(): { el: HTMLElement; setLargest(mm: number): void } {
  const max = h("p", { class: "hint" });
  const bar = h("div", { class: "diff-bar", style: `background: linear-gradient(90deg, ${INWARD}, ${NEUTRAL}, ${OUTWARD})` });
  const el = h("div", { class: "diff-legend", role: "group", "aria-label": t.diffLegend },
    bar,
    h("div", { class: "diff-ticks" }, h("span", {}, `−${SCALE_MM} mm`), h("span", {}, "0"), h("span", {}, `+${SCALE_MM} mm`)),
    h("div", { class: "diff-ticks" }, h("span", {}, t.diffInward), h("span", {}, t.diffOutward)),
    max);
  return { el, setLargest: (mm) => { max.textContent = t.diffLargest(mm.toFixed(1).replace(".", ",")); } };
}
