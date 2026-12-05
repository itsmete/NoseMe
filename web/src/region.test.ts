import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { contour, fullWeights, HATCH_GLSL, hatchAmount, withHatch } from "./region";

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
