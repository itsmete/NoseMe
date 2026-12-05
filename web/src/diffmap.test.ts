import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { bandGlsl, diffMaterial, FADE_S, fadeStep, legendSides, LIT_GLSL, reveal, revealStart, signedMove, STEPS, tickLabels } from "./diffmap";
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

describe("tickLabels", () => {
  it("labels the floors with a decimal comma, the top one open", () => expect(tickLabels()).toEqual(["0,1", "0,5", "1", "1,5", "2+"]));
});

describe("STEPS", () => {
  it("has five rising floors with the draft's two scales (#216)", () => {
    expect(STEPS.map((s) => s.mm)).toEqual([0.1, 0.5, 1, 1.5, 2]);
    expect(STEPS.map((s) => s.out)).toEqual(["#F3DCCF", "#ECB89F", "#E58A68", "#E8472C", "#A32913"]);
    expect(STEPS.map((s) => s.color)).toEqual(["#C8D0DE", "#A9B5CC", "#7686A8", "#56658A", "#36405A"]);
  });
});

describe("legendSides", () => {
  const [inn, out] = legendSides();
  it("reads inward from 2+ down to 0,1, the deepest cool step first", () => {
    expect(inn.ticks).toEqual(["2+", "1", "0,1"]);
    expect(inn.colors[0]).toBe("#36405A");
  });
  it("reads outward from 0,1 up to 2+, so both scales meet at 0,1", () => {
    expect(out.ticks).toEqual(["0,1", "1", "2+"]);
    expect(out.colors).toEqual(STEPS.map((s) => s.out));
  });
  it("names the sides İçeri and Dışarı", () => expect([inn.name, out.name]).toEqual(["İçeri", "Dışarı"]));
});

describe("bandGlsl", () => {
  const src = bandGlsl();
  it("blends each floor in over about a pixel, so band edges are smooth", () => {
    for (const s of STEPS) expect(src).toContain(`smoothstep(${s.mm.toFixed(2)} - w, ${s.mm.toFixed(2)} + w, a)`);
  });
  it("cuts the bands by the size of the move", () => expect(src).toContain("float a = abs(vD)"));
  it("takes the outward scale for a positive move and the inward one for a negative", () => expect(src).toContain("side = step(0., vD)"));
  it("leaves the skin as it is under the first floor", () => expect(src).toContain("dOn = 0."));
  it("draws a thin line on each floor", () => expect(src.match(/abs\(a - /g)).toHaveLength(STEPS.length));
  it("never divides by a zero width where the move is flat", () => expect(src).toContain("max(fwidth(a) * .8, 1e-4)"));
  it("lays the band on the lit skin at 92 %", () => expect(LIT_GLSL).toContain(".92 * dOn"));
});

describe("diffMaterial", () => {
  const skin = new THREE.MeshPhysicalMaterial({ map: new THREE.Texture() });
  const fade = { value: 0 };
  const compiled = () => {
    const sh = { uniforms: {}, vertexShader: "#include <common>\n#include <begin_vertex>",
      fragmentShader: "#include <common>\n#include <color_fragment>\n#include <opaque_fragment>\n#include <dithering_fragment>" } as THREE.WebGLProgramParametersWithUniforms;
    diffMaterial(skin, fade).onBeforeCompile(sh, {} as THREE.WebGLRenderer);
    return sh;
  };
  it("keeps the skin's texture under the bands", () => expect((diffMaterial(skin) as THREE.MeshPhysicalMaterial).map).toBe(skin.map));
  it("reads each vertex's move from the dmm attribute", () => expect(compiled().vertexShader).toContain("vD = dmm;"));
  it("works out the band after the base color and paints it after the light, with the mouth dark inside", () => {
    const f = compiled().fragmentShader;
    expect(f.indexOf("dOn = max(dOn, k)")).toBeGreaterThan(f.indexOf("#include <color_fragment>"));
    expect(f.indexOf("outgoingLight = mix(outgoingLight, dBand")).toBeLessThan(f.indexOf("#include <opaque_fragment>"));
    expect(f).toContain(INSIDE);
  });
  it("shares the fade progress with the shader as uDiff", () => {
    const sh = compiled();
    expect(sh.uniforms.uDiff).toBe(fade);
    expect(sh.fragmentShader).toContain("uniform float uDiff;");
  });
});

describe("opening fade (design #275)", () => {
  it("lasts about half a second", () => expect(FADE_S).toBe(0.45));
  it("starts the biggest moves at once", () => {
    expect(revealStart(2)).toBe(0);
    expect(revealStart(-5)).toBe(0);
    expect(reveal(0.01, 3)).toBeGreaterThan(0);
  });
  it("starts smaller moves later, the smallest last", () => {
    const starts = [2, 1.5, 1, 0.5, 0.1].map(revealStart);
    for (let i = 1; i < starts.length; i++) expect(starts[i]).toBeGreaterThan(starts[i - 1]!);
    expect(revealStart(0.1)).toBeCloseTo(0.35625, 6);
  });
  it("gives no move the latest start, and still shows every band by the end", () => {
    expect(revealStart(0)).toBeCloseTo(0.375, 6);
    expect(reveal(revealStart(0), 0)).toBeCloseTo(0, 6);
    for (const mm of [0, 0.1, 1, -2]) expect(reveal(1, mm)).toBe(1);
  });
  it("matches the shader's reveal line", () => expect(bandGlsl()).toContain("clamp(uDiff * 1.6 - (1. - min(a / 2., 1.)) * .6, 0., 1.)"));
  it("eases toward the goal on wall time, both ways", () => {
    expect(fadeStep(0, 1, FADE_S / 2)).toBeCloseTo(0.1 / FADE_S, 6); // a stall counts as 0.1 s at most
    expect(fadeStep(0, 1, 0.045)).toBeCloseTo(0.1, 6);
    expect(fadeStep(0.95, 1, 0.1)).toBe(1);
    expect(fadeStep(0.05, 0, 0.1)).toBe(0);
  });
  it("is instant with reduced motion", () => {
    expect(fadeStep(0, 1, 0, true)).toBe(1);
    expect(fadeStep(1, 0, 0, true)).toBe(0);
    expect(reveal(0.001, 0, true)).toBe(1);
    expect(reveal(0, 2, true)).toBe(0);
  });
});
