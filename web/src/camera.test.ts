import { describe, expect, it } from "vitest";
import { ease, type Pose, poseAt } from "./camera";
import type { Vec3 } from "./types";

const near = (got: Vec3, want: Vec3) => want.forEach((w, i) => expect(got[i]).toBeCloseTo(w, 9));
const dist = (p: Pose) => Math.hypot(...p.position.map((c, i) => c - p.target[i]));
// Same as views_example.json: target (0,20,80), 900 mm away.
const pose = (position: Vec3): Pose => ({ position, target: [0, 20, 80], up: [0, 1, 0] });
const front = pose([0, 20, 980]);
const right90 = pose([-900, 20, 80]);
const left90 = pose([900, 20, 80]);

describe("ease", () => {
  it("starts at 0, ends at 1, passes 0.5 halfway and never goes back", () => {
    expect([ease(0), ease(0.5), ease(1)]).toEqual([0, 0.5, 1]);
    for (let t = 0; t < 1; t += 0.05) expect(ease(t + 0.05)).toBeGreaterThanOrEqual(ease(t));
  });
});

describe("poseAt", () => {
  it("is the start pose at 0 and the end pose at 1", () => {
    expect(poseAt(front, right90, 0)).toBe(front);
    expect(poseAt(front, right90, 1)).toBe(right90);
  });

  it("swings around the target at the same distance, so it never cuts through the head", () => {
    for (const t of [0.25, 0.5, 0.75]) expect(dist(poseAt(front, right90, t))).toBeCloseTo(900, 6);
  });

  it("is halfway round at 0.5: front to right profile passes the 45 degree point", () => {
    // Offset (0,0,900) to (-900,0,0): at 45 degrees it is 900 * (-sqrt(1/2), 0, sqrt(1/2)).
    near(poseAt(front, right90, 0.5).position, [-900 * Math.SQRT1_2, 20, 80 + 900 * Math.SQRT1_2]);
  });

  it("goes from one profile to the other in front of the face, not behind the head", () => {
    near(poseAt(left90, right90, 0.5).position, [0, 20, 980]);
    expect(dist(poseAt(left90, right90, 0.3))).toBeCloseTo(900, 6);
  });

  it("changes the distance smoothly when the views are at different distances", () => {
    const far = pose([0, 20, 1880]); // 1800 away
    expect(dist(poseAt(front, far, 0.5))).toBeCloseTo(1350, 6);
  });

  it("moves the target in a straight line", () => {
    const b = { ...right90, target: [10, 30, 80] as Vec3, position: [-890, 30, 80] as Vec3 };
    near(poseAt(front, b, 0.5).target, [5, 25, 80]);
  });

  it("goes over the top when the views look straight at each other along Z", () => {
    const back = pose([0, 20, -820]);
    const mid = poseAt(front, back, 0.5);
    near(mid.position, [0, 920, 80]);
  });
});
