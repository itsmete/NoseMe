import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { colorFor, diffColors, INWARD, largest, NEUTRAL, OUTWARD, SCALE_MM, signedMove } from "./diffmap";

const lin = (hex: string) => new THREE.Color(hex).toArray();
const close = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6));

describe("signedMove", () => {
  // Two vertices, both with normal +Z.
  const base = [0, 0, 0, 10, 0, 0];
  const normals = [0, 0, 1, 0, 0, 1];

  it("is zero where nothing moved", () => {
    expect(Array.from(signedMove(base, base, normals))).toEqual([0, 0]);
  });

  it("is positive for a move outward along the normal", () => {
    expect(signedMove(base, [0, 0, 2, 10, 0, 0], normals)[0]).toBeCloseTo(2, 6);
  });

  it("is negative for a move inward", () => {
    expect(signedMove(base, [0, 0, -3, 10, 0, 0], normals)[0]).toBeCloseTo(-3, 6);
  });

  it("counts the whole distance of a sideways move", () => {
    // 3 mm sideways and 4 mm out: 5 mm, outward.
    expect(signedMove(base, [3, 0, 4, 10, 0, 0], normals)[0]).toBeCloseTo(5, 6);
  });

  it("shows a purely sideways move as positive, not as nothing", () => {
    expect(signedMove(base, [0, 1.5, 0, 10, 0, 0], normals)[0]).toBeCloseTo(1.5, 6);
  });
});

describe("colorFor", () => {
  it("is the neutral gray at 0 mm", () => close(colorFor(0), lin(NEUTRAL)));
  it("is full red at the scale end outward", () => close(colorFor(SCALE_MM), lin(OUTWARD)));
  it("is full blue at the scale end inward", () => close(colorFor(-SCALE_MM), lin(INWARD)));

  it("stops at the scale end beyond it", () => close(colorFor(3 * SCALE_MM), lin(OUTWARD)));

  it("is halfway between gray and red at half the scale", () => {
    const mid = lin(NEUTRAL), red = lin(OUTWARD);
    close(colorFor(SCALE_MM / 2), mid.map((m, i) => (m + red[i]) / 2));
  });
});

describe("diffColors", () => {
  it("gives one triple per vertex", () => {
    const c = diffColors([0, SCALE_MM]);
    expect(c.length).toBe(6);
    close(Array.from(c.slice(3)), lin(OUTWARD));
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
});
