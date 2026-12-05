import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { bandGlsl, diffMaterial, moveSizes, STEPS, stepOf, tickLabels } from "./diffmap";
import { INSIDE } from "./look";


describe("moveSizes", () => {
  it("is the whole distance, sideways moves too, and 0 where nothing moved", () => {
    const s = moveSizes([0, 0, 0, 10, 0, 0, 1, 1, 1], [3, 0, 4, 10, -1.5, 0, 1, 1, 1]);
    expect(Array.from(s)).toEqual([5, 1.5, 0]);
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
  it("has five rising floors with the accent on top", () => {
    expect(STEPS.map((s) => s.mm)).toEqual([0.1, 0.5, 1, 1.5, 2]);
    expect(STEPS[4].color).toBe("#E8472C");
  });
});

describe("bandGlsl", () => {
  const src = bandGlsl();
  it("blends each floor in over about a pixel, so band edges are smooth", () => {
    for (const s of STEPS) expect(src).toContain(`smoothstep(${s.mm.toFixed(2)} - w, ${s.mm.toFixed(2)} + w, vD)`);
  });
  it("draws a thin line on each floor", () => expect(src.match(/abs\(vD - /g)).toHaveLength(STEPS.length));
  it("never divides by a zero width where the move is flat", () => expect(src).toContain("max(fwidth(vD) * .8, 1e-4)"));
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
