import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Tool } from "./types";
import { arrowSpecs, contour, dimmed, fullWeights, HATCH_GLSL, hatchAmount, withHatch } from "./region";

describe("fullWeights", () => {
  it("puts each listed weight on its vertex and 0 elsewhere", () =>
    expect(Array.from(fullWeights(4, { indices: [1, 3], weights: [0.5, 1] }))).toEqual([0, 0.5, 0, 1]));
  it("skips an index past the mesh", () => expect(Array.from(fullWeights(2, { indices: [5], weights: [1] }))).toEqual([0, 0]));
});

describe("hatchAmount", () => {
  it("gives no hatch under 0.15, full hatch from 0.25 and a soft edge between", () => {
    const a = hatchAmount(Float32Array.from([0, 0.15, 0.2, 0.25, 0.9]));
    expect(a[0]).toBe(0);
    expect(a[1]).toBeCloseTo(0, 5); // 0.15 in float32 is a hair above 0.15
    expect(a[2]).toBeCloseTo(0.5, 5);
    expect(a[3]).toBeCloseTo(1, 5);
    expect(a[4]).toBe(1);
  });
});

describe("contour", () => {
  // Two triangles over a square, 0-1-2 and 0-2-3; only vertex 1 is inside the region.
  const index = [0, 1, 2, 0, 2, 3];
  it("finds the two crossings of a face the 0.2 weight runs through", () => {
    const c = contour([0, 0.6, 0, 0], index);
    expect(c).toHaveLength(1);
    expect(c[0]).toEqual([[0, 1, 0.2 / 0.6], [1, 2, (0.2 - 0.6) / (0 - 0.6)]]);
  });
  it("finds no outline when the whole face is inside or outside", () => {
    expect(contour([1, 1, 1, 1], index)).toEqual([]);
    expect(contour([0, 0, 0, 0], index)).toEqual([]);
  });
});

describe("withHatch", () => {
  it("keeps the material's own shader change and adds the 25 % accent stripes after it", () => {
    const mat = new THREE.MeshStandardMaterial();
    mat.onBeforeCompile = (sh) => { sh.fragmentShader += "\n// mouth"; };
    withHatch(mat, 2);
    const sh = { uniforms: {} as Record<string, THREE.IUniform>, vertexShader: "#include <common>\n#include <begin_vertex>",
      fragmentShader: "#include <common>\n#include <dithering_fragment>" } as THREE.WebGLProgramParametersWithUniforms;
    mat.onBeforeCompile(sh, {} as THREE.WebGLRenderer);
    expect(sh.fragmentShader).toContain("// mouth");
    expect(sh.fragmentShader).toContain(HATCH_GLSL);
    expect(sh.vertexShader).toContain("vSel = sel;");
    expect(sh.uniforms.uHatch!.value).toBe(14); // 7 px at a pixel ratio of 2
  });
});

describe("direction arrows (#367, the draft's arrowHalves)", () => {
  // Mesh units are meters: four vertices of a nose 2 cm out, two left and two right of the midline (±3 mm).
  const pos = [-0.003, 0, 0.02, -0.003, 0.002, 0.02, 0.003, 0, 0.02, 0.003, 0.002, 0.02];
  const normals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
  const base: Omit<Tool, "kind"> = { id: "t", label: { tr: "" }, level: "core", unit: "mm", min: -4, max: 4, step: 0.1, default: 0, reference_view: "front", symmetric: true, indices: [0, 1, 2, 3], weights: [1, 1, 1, 0.5] };
  it("draws one arrow along the mean move from the core's centre", () => {
    const a = arrowSpecs(pos, normals, { ...base, kind: "displace", vectors: [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]] });
    expect(a).toHaveLength(1);
    expect("u" in a[0]! && a[0].u).toEqual([0, 0, 1]);
    expect(a[0]!.at[2]).toBeCloseTo(0.02 + 0.015, 9); // 15 mm off the skin along the move
  });
  it("draws one arrow per side when the sides move apart (a width tool)", () => {
    const a = arrowSpecs(pos, normals, { ...base, kind: "displace", vectors: [[-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0]] });
    expect(a.map((x) => ("u" in x ? x.u[0] : 0))).toEqual([-1, 1]);
    expect(a[0]!.at[0]).toBeCloseTo(-0.003 - 0.015, 9); // each side 15 mm out along its own move
    expect(a[1]!.at[0]).toBeCloseTo(0.003 + 0.015, 9);
  });
  it("leaves out vertices under weight .6", () => {
    const a = arrowSpecs(pos, normals, { ...base, kind: "displace", vectors: [[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, -9, 0]] });
    expect("u" in a[0]! && a[0].u).toEqual([0, 1, 0]); // the .5 vertex with the opposite move does not count
  });
  it("draws an arc about the pivot (mm) for a rotation, in mesh units", () => {
    const a = arrowSpecs(pos, normals, { ...base, kind: "rotate", pivot: [0, -10, 0], axis: [-2, 0, 0] });
    expect("center" in a[0]! && a[0].center).toEqual([0, -0.01, 0]);
    expect("axis" in a[0]! && a[0].axis).toEqual([-1, 0, 0]);
  });
  it("keeps the arrow of the value's direction ink, and only the hovered end's while a step button is under the pointer", () => {
    expect(dimmed(2, null)).toEqual({ pos: false, neg: true });
    expect(dimmed(-1, null)).toEqual({ pos: true, neg: false });
    expect(dimmed(0, null)).toEqual({ pos: false, neg: false });
    expect(dimmed(2, "neg")).toEqual({ pos: true, neg: false });
  });
});

