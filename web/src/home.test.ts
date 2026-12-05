import { describe, expect, it } from "vitest";
import { frameDue, heroYaw } from "./home-head";

describe("home head", () => {
  it("swings slowly around the front", () => {
    expect(heroYaw(0)).toBe(0);
    expect(heroYaw(4)).toBeCloseTo(0.45, 6);
    expect(heroYaw(12)).toBeCloseTo(-0.45, 6);
    for (let s = 0; s < 16; s += 0.5) expect(Math.abs(heroYaw(s))).toBeLessThanOrEqual(0.45);
  });
  it("draws at most 30 frames a second", () => {
    expect(frameDue(1000, 1000 - 33.4)).toBe(true);
    expect(frameDue(1000, 1000 - 16.7)).toBe(false);
  });
});
