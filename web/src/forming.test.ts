import { describe, expect, it } from "vitest";
import { formingWeights } from "./forming";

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
});
