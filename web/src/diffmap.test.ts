import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { colorFor, diffColors, largest, mmText, noseMask, signedMove, STEPS, stepOf, tickLabels, UNCHANGED } from "./diffmap";

const lin = (hex: string) => new THREE.Color(hex).toArray();
const close = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6));

describe("signedMove", () => {
  it("is the whole distance, signed by the base normal, and 0 where nothing moved", () => {
    const normals = [0, 0, 1, 0, 0, 1, 0, 0, 1];
    const s = signedMove([0, 0, 0, 10, 0, 0, 1, 1, 1], [3, 0, 4, 10, 0, -1.5, 1, 1, 1], normals);
    expect(Array.from(s)).toEqual([5, -1.5, 0]);
  });
});

describe("stepOf", () => {
  it("is -1 under 0.1 mm", () => expect([0, 0.09].map(stepOf)).toEqual([-1, -1]));
  it("puts a move on a floor into that floor's band", () => expect([0.1, 0.5, 1, 1.5, 2].map(stepOf)).toEqual([0, 1, 2, 3, 4]));
  it("keeps a move between floors in the lower band", () => expect([0.3, 0.99, 1.2, 1.7].map(stepOf)).toEqual([0, 1, 2, 3]));
  it("puts everything from 2 mm up into the top band", () => expect(stepOf(7)).toBe(STEPS.length - 1));
  it("labels the floors with a decimal comma, the top one open", () => expect(tickLabels()).toEqual(["0,1", "0,5", "1", "1,5", "2+"]));
});

describe("colorFor", () => {
  it("has five rising floors, lavender inward and warm up to the accent outward", () => {
    expect(STEPS.map((s) => s.mm)).toEqual([0.1, 0.5, 1, 1.5, 2]);
    expect(STEPS[0].color).toBe("#C8D0DE");
    expect(STEPS[3].out).toBe("#E8472C");
  });
  it("keeps the neutral tone under the first floor, either way", () => {
    close(colorFor(0.05), lin(UNCHANGED));
    close(colorFor(-0.05), lin(UNCHANGED));
  });
  it("picks the band by size and the hue by sign", () => {
    close(colorFor(0.6), lin(STEPS[1].out));
    close(colorFor(-0.6), lin(STEPS[1].color));
    close(colorFor(-3), lin(STEPS[4].color));
  });
});

describe("diffColors", () => {
  it("gives one triple per vertex", () => {
    const c = diffColors([0, 3]);
    expect(c.length).toBe(6);
    close(Array.from(c.slice(3)), lin(STEPS[4].out));
  });

  it("writes into the given array without making a new one", () => {
    const out = new Float32Array(6);
    expect(diffColors([0, 0], out)).toBe(out);
  });
});

describe("largest", () => {
  it("is the largest size, inward or outward", () => {
    expect(largest([0.5, -2.5, 1])).toBe(2.5);
  });

  it("is 0 when nothing moved", () => {
    expect(largest([0, 0])).toBe(0);
  });

  it("leaves out the nose: tool weights of 0.2 or more", () => {
    const nose = noseMask(5, [{ indices: [1, 2], weights: [1, 0.1] }, { indices: [3], weights: [0.2] }]);
    expect(Array.from(nose)).toEqual([0, 1, 0, 1, 0]);
    expect(largest([0.2, 4, 0.6, 3, 0], nose)).toBe(0.6);
    expect(Array.from(noseMask(2, [{ indices: [5], weights: [1] }]))).toEqual([0, 0]);
  });

  it("goes into the caption to one decimal, with a comma", () => expect([0.6, 2, 1.04].map((v) => mmText(v, 1))).toEqual(["0,6", "2,0", "1,0"]));
});
