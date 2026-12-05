import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { bandGlsl, diffMaterial, signedMove, STEPS, stepOf, tickLabels } from "./diffmap";
import { INSIDE } from "./look";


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

describe("stepOf", () => {
  it("is -1 under 0.1 mm", () => expect([0, 0.09].map(stepOf)).toEqual([-1, -1]));
  it("puts a move on a floor into that floor's band", () => expect([0.1, 0.5, 1, 1.5, 2].map(stepOf)).toEqual([0, 1, 2, 3, 4]));
  it("keeps a move between floors in the lower band", () => expect([0.3, 0.99, 1.2, 1.7].map(stepOf)).toEqual([0, 1, 2, 3]));
  it("puts everything from 2 mm up into the top band", () => expect(stepOf(7)).toBe(STEPS.length - 1));
  it("labels the floors with a decimal comma, the top one open", () => expect(tickLabels()).toEqual(["0,1", "0,5", "1", "1,5", "2+"]));
});

describe("STEPS", () => {
  it("has five rising floors, lavender inward and warm up to the accent outward", () => {
    expect(STEPS.map((s) => s.mm)).toEqual([0.1, 0.5, 1, 1.5, 2]);
    expect([STEPS[0].color, STEPS[3].out, STEPS[4].out]).toEqual(["#C8D0DE", "#E8472C", "#A32913"]);
  });
});

describe("bandGlsl", () => {
  const src = bandGlsl();
  it("blends each floor in over about a pixel, so band edges are smooth", () => {
    for (const s of STEPS) expect(src).toContain(`smoothstep(${s.mm.toFixed(2)} - w, ${s.mm.toFixed(2)} + w, a)`);
  });
  it("cuts the bands by the size of the move", () => expect(src).toContain("float a = abs(vD)"));
  it("takes the inward hue for a negative move and the outward hue otherwise", () => expect(src).toContain("vec3 band = vD < 0. ? bIn : bOut;"));
  it("draws a thin line on each floor", () => expect(src.match(/abs\(a - /g)).toHaveLength(STEPS.length));
  it("never divides by a zero width where the move is flat", () => expect(src).toContain("max(fwidth(a) * .8, 1e-4)"));
});

describe("diffMaterial", () => {
  const compiled = () => {
    const sh = { vertexShader: "#include <common>\n#include <begin_vertex>",
      fragmentShader: "#include <common>\n#include <color_fragment>\n#include <dithering_fragment>" } as THREE.WebGLProgramParametersWithUniforms;
    diffMaterial().onBeforeCompile(sh, {} as THREE.WebGLRenderer);
    return sh;
  };
  it("reads each vertex's move from the dmm attribute", () => expect(compiled().vertexShader).toContain("vD = dmm;"));
  it("cuts the bands after the base color and keeps the mouth dark inside", () => {
    const f = compiled().fragmentShader;
    expect(f.indexOf("diffuseColor.rgb = mix(band")).toBeGreaterThan(f.indexOf("#include <color_fragment>"));
    expect(f).toContain(INSIDE);
  });
});
