import { describe, expect, it } from "vitest";
import { faceQuality, insidePolygon, toGray } from "./metrics";
import { headAngles, slotForYaw } from "./pose";

// Column-major 4x4 with translation, as MediaPipe gives it. Built by hand, independent of headAngles.
const rad = (d: number) => (d * Math.PI) / 180;
function aboutY(d: number, scale = 1) {
  const c = Math.cos(rad(d)) * scale, s = Math.sin(rad(d)) * scale;
  return [c, 0, -s, 0, 0, scale, 0, 0, s, 0, c, 0, 1, 2, -40, 1];
}
function aboutX(d: number) {
  const c = Math.cos(rad(d)), s = Math.sin(rad(d));
  return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, -40, 1];
}

describe("headAngles", () => {
  it("is negative when the nose points to the right of the photo", () => {
    expect(headAngles(aboutY(45)).yaw).toBeCloseTo(-45, 6);
    expect(headAngles(aboutY(-45)).yaw).toBeCloseTo(45, 6);
  });
  it("ignores a uniform scale", () => expect(headAngles(aboutY(30, 1.7)).yaw).toBeCloseTo(-30, 6));
  it("is positive pitch when the nose points up", () => expect(headAngles(aboutX(-20)).pitch).toBeCloseTo(20, 6));
  it("reads row-major data the same way", () => {
    const m = aboutY(40);
    const rows = [0, 1, 2, 3].flatMap((r) => [0, 1, 2, 3].map((c) => m[c * 4 + r]!));
    expect(headAngles(rows).yaw).toBeCloseTo(-40, 6);
  });
});

describe("slotForYaw", () => {
  it.each([
    [0, "front"], [15, "front"], [-39, "right45"], [39, "left45"], [-52, "right45"],
    [-70, "right90"], [88, "left90"],
  ])("%d degrees is %s", (yaw, slot) => expect(slotForYaw(yaw)).toBe(slot));
  it.each([20, -57, 130])("suggests nothing when unsure (%d)", (yaw) => expect(slotForYaw(yaw)).toBeNull());
});

describe("faceQuality", () => {
  const size = 32;
  const image = (f: (x: number, y: number) => number) =>
    Float32Array.from({ length: size * size }, (_, i) => f(i % size, Math.floor(i / size)));
  const all = () => true;

  it("gives a flat image no sharpness and its mean brightness", () => {
    expect(faceQuality(image(() => 51), size, size, all)).toEqual({ sharpness: 0, brightness: 0.2 });
  });
  it("ranks hard edges above a soft ramp", () => {
    const hard = faceQuality(image((x) => ((x >> 2) % 2) * 255), size, size, all);
    const soft = faceQuality(image((x) => x * 8), size, size, all);
    expect(hard.sharpness).toBeGreaterThan(soft.sharpness * 10);
  });
  it("converts RGBA to gray and tests the polygon", () => {
    expect(toGray([255, 255, 255, 255])[0]).toBeCloseTo(255, 3);
    const square = [{ x: 0, y: 0 }, { x: 4, y: 0 }, { x: 4, y: 4 }, { x: 0, y: 4 }];
    expect([insidePolygon(2, 2, square), insidePolygon(5, 2, square)]).toEqual([true, false]);
  });
});
