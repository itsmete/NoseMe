import { describe, expect, it } from "vitest";
import { BUNDLES, formingWeights, moteSeeds, regionWeight, smoothOver, strandAttributes, strandPoint } from "./forming";

// Four points in mm, head frame (+Z is where the face looks): the nose tip, a cheek, the back of the head, the crown.
const tip = [0, 0, 100], cheek = [60, 0, 40], back = [0, 0, -100], crown = [0, 100, 0];
const w = formingWeights([...tip, ...cheek, ...back, ...crown]);

describe("formingWeights", () => {
  it("starts the order at the nose tip and ends it at the farthest point", () => {
    expect(w.order[0]).toBe(0);
    expect(w.order[2]).toBe(1); // the back is 200 mm away, the farthest
    expect(w.order[1]).toBeCloseTo(Math.hypot(60, 60) / 200, 5);
  });
  it("draws the grid strongest on the nose", () => expect(w.region[0]).toBe(1));
  it("draws the grid faintest at the back of the head", () => expect(w.region[2]).toBeCloseTo(0.16, 5));
  it("draws the face stronger than the crown", () => expect(w.region[1]).toBeGreaterThan(w.region[3]!));
  it("smooths the regions over the mesh when given the triangles", () => {
    const s = formingWeights([...tip, ...cheek, ...back], [0, 1, 2]);
    const mean = (1 + 0.5 + 0.16) / 3;
    expect(s.region[0]).toBeCloseTo(mean, 5); // a single triangle: everyone ends on the mean
    expect(s.order).toEqual(formingWeights([...tip, ...cheek, ...back]).order);
  });
});

// Offsets in mm from the nose tip on the CC0 demo head (+Y up, the face toward +Z), as in the draft's FLAME masks.
describe("regionWeight", () => {
  it("weights the nose 1, up to the bridge", () => {
    expect(regionWeight(0, 0, 0)).toBe(1);
    expect(regionWeight(0, 32, -20)).toBe(1);
  });
  it("weights the eyes and the lips 0.85", () => {
    expect(regionWeight(32, 30, -40)).toBe(0.85);
    expect(regionWeight(-32, 30, -40)).toBe(0.85);
    expect(regionWeight(0, -45, -25)).toBe(0.85);
  });
  it("weights the forehead 0.62", () => expect(regionWeight(0, 80, -30)).toBe(0.62));
  it("dims the ears to 0.28, the scalp and the back to 0.16 and the neck to 0.1", () => {
    expect(regionWeight(80, 10, -120)).toBe(0.28);
    expect(regionWeight(0, 140, -90)).toBe(0.16);
    expect(regionWeight(0, 0, -210)).toBe(0.16);
    expect(regionWeight(0, -100, -80)).toBe(0.1);
  });
  it("keeps the cheeks at 0.5", () => expect(regionWeight(55, -10, -50)).toBe(0.5));
});

describe("smoothOver", () => {
  it("averages each value with its neighbours, once per pass", () => {
    // two triangles sharing the edge 1-2: 0 and 3 do not touch
    const v = Float32Array.from([1, 0, 0, 0]), idx = [0, 1, 2, 1, 3, 2];
    const once = smoothOver(v, idx, 1);
    expect(once[0]).toBeCloseTo(1 / 3, 5); // itself, 1 and 2
    expect(once[1]).toBeCloseTo(1 / 5, 5); // itself, 0, 3 and 2 twice (the shared edge counts per face, as in the draft)
    expect(once[3]).toBe(0);
    expect(smoothOver(v, idx, 0)).toBe(v);
    expect(smoothOver(v, idx, 12)[3]).toBeGreaterThan(0); // after a few passes it reaches the far corner
  });
  it("leaves a vertex with no triangle as it is", () => expect(smoothOver(Float32Array.from([0.3, 1]), [], 5)[0]).toBeCloseTo(0.3, 6));
});

describe("strands", () => {
  it("has seven bundles, the last two of four lines", () => {
    expect(BUNDLES).toHaveLength(7);
    expect(BUNDLES.map((b) => b[6])).toEqual([5, 5, 5, 5, 5, 4, 4]);
  });
  it("lays each line as 200 segments, spread -1..1 across the bundle", () => {
    const { u, k } = strandAttributes(5, 200);
    expect(u.length).toBe(5 * 200 * 2);
    expect(u[0]).toBe(0); expect(u[1]).toBeCloseTo(1 / 200, 6); expect(u[399]).toBe(1);
    expect([k[0], k[400], k[u.length - 1]]).toEqual([-1, -0.5, 1]);
    expect(strandAttributes(1, 4).k.every((v) => v === 0)).toBe(true);
  });
  it("swells only a few percent off the radius", () => {
    for (let t = 0; t < 20; t += 0.7) for (let u = 0; u < 1; u += 0.05) {
      const [x, y, z] = strandPoint(u, 0, 100, t, 1, 0.3);
      expect(Math.abs(Math.hypot(x, z) - 100)).toBeLessThanOrEqual(3.4 + 1e-9);
      expect(Math.abs(y)).toBeLessThanOrEqual(3.5 + 1e-9);
    }
  });
  it("swells less when the job is not live", () => {
    const amp = (live: number) => Math.max(...Array.from({ length: 50 }, (_, i) => Math.abs(strandPoint(i / 50, 0, 100, 0, live, 0)[1])));
    expect(amp(0)).toBeLessThan(amp(1) * 0.4);
  });
  it("offsets the lines of a bundle by 2.2 mm each side", () => {
    const r = (k: number) => Math.hypot(...([0, 2].map((i) => strandPoint(0.25, k, 100, 0, 0, 0)[i]!) as [number, number]));
    // 4.4 mm apart, give or take the per-line swell (at most 2 × 0.012 × 0.35 × 100 mm when still)
    expect(Math.abs(r(1) - r(-1) - 4.4)).toBeLessThanOrEqual(0.84 + 1e-9);
  });
});

describe("moteSeeds", () => {
  it("keeps particles on a loose shell within the head height", () => {
    const s = moteSeeds(520, 100, () => 0.999);
    expect(s.aA.length).toBe(520);
    expect(s.aR[0]).toBeCloseTo(1.6494, 3);
    expect(Math.abs(s.aY[0]!)).toBeLessThanOrEqual(95);
    expect(moteSeeds(1, 100, () => 0).aZ[0]).toBeCloseTo(1.8, 5);
  });
});
