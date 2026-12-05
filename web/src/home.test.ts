import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { curtainSpan, fillSpan, frameDue, HUMP, mmLabel, onGrid, pressed, prints, SCAN_MS, scanCut, scanRange, shownValue, STEP_YAWS, sweep } from "./home-head";
import { stepCount, titleTones } from "./home";

describe("home head", () => {
  it("draws at most 30 frames a second", () => {
    expect(frameDue(1000, 1000 - 33.4)).toBe(true);
    expect(frameDue(1000, 1000 - 16.7)).toBe(false);
  });
});

describe("curtain sweep", () => {
  it("holds at one end first", () => expect(sweep(1)).toBe(1));
  it("holds at the other end in the middle of the loop", () => expect(sweep(4.5)).toBe(0));
  it("moves halfway between the holds", () => expect(sweep(2.7)).toBeCloseTo(0.5, 6)); // (0.18 + 0.12) * 9 s
  it("repeats every 9 seconds", () => expect(sweep(9 + 3)).toBeCloseTo(sweep(3), 9));
  it("stays between 0 and 1", () => {
    for (let s = 0; s < 9; s += 0.1) expect(Math.abs(sweep(s) - 0.5)).toBeLessThanOrEqual(0.5);
  });
});

describe("curtainSpan", () => {
  it("runs from 30 px past a nose on the left to halfway to the middle", () => expect(curtainSpan(200, 400)).toEqual([170, 300]));
  it("runs from halfway to 30 px past a nose on the right", () => expect(curtainSpan(600, 400)).toEqual([500, 630]));
});

describe("scanCut", () => {
  it("starts above the head", () => expect(scanCut(0, -1, 1)).toBe(1));
  it("comes down fast, then slows", () => expect(scanCut(750, -1, 1)!).toBeCloseTo(1 - 2 * (1 - 0.5 ** 2.2), 9));
  it("ends after 1,5 s at most", () => {
    expect(SCAN_MS).toBe(1500);
    expect(scanCut(1499, -1, 1)).not.toBeNull();
    expect(scanCut(1500, -1, 1)).toBeNull();
  });
  it("skips straight to the head when the wall clock ran ahead", () => expect(scanCut(60_000, -1, 1)).toBeNull());
});

describe("titleTones", () => {
  it("draws the words after the first comma lighter", () =>
    expect(titleTones("Ameliyattan önce, kendi yüzünüzde görün.").map((w) => w.soft)).toEqual([false, false, true, true, true]));
  it("keeps a title without a comma in one tone", () => expect(titleTones("Bir iki").every((w) => !w.soft)).toBe(true));
});

describe("how it works (#252)", () => {
  it("counts the steps as the draft does", () => expect(stepCount(0, 3)).toBe("1 / 3"));
  it("lays the prints down front, right, left with their tags", () =>
    expect(prints(["Ön", "Sağ çapraz", "Sol çapraz"])).toEqual([[0, "Ön"], [45, "Sağ çapraz"], [-45, "Sol çapraz"]]));
  it("draws every print and the mesh from the same set of turns", () =>
    expect(STEP_YAWS).toEqual(expect.arrayContaining([0, 45, -45, 30])));
  it("writes a negative value with a real minus and a comma", () => expect(mmLabel(-2)).toBe("−2,0 mm"));
  it("writes a positive value with a plus", () => expect(mmLabel(1.5)).toBe("+1,5 mm"));
  it("writes zero without a sign, also for a float just off zero", () => expect(mmLabel(-0.0000001)).toBe("0,0 mm"));
});

describe("live dorsal hump slider (#255)", () => {
  it("uses the editor's range and starts at −2 mm", () => expect(HUMP).toEqual({ min: -4, max: 2, step: 0.1, start: -2 }));
  it("keeps a value below the range at −4 mm", () => expect(onGrid(-4.3)).toBe(-4));
  it("keeps a value above the range at +2 mm", () => expect(onGrid(2.25)).toBe(2));
  it("rounds to 0,1 mm steps without float dust", () => {
    expect(onGrid(-1.234)).toBe(-1.2);
    expect(onGrid(0.1 + 0.2)).toBe(0.3);
  });
  it("shows the value with Sonrası pressed", () => expect(shownValue(true, -2.5)).toBe(-2.5));
  it("shows the head as it is with Öncesi pressed", () => expect(shownValue(false, -2.5)).toBe(0));
  it("presses exactly one of Öncesi and Sonrası", () => {
    expect(pressed(true)).toEqual([false, true]);
    expect(pressed(false)).toEqual([true, false]);
  });
  it("fills from the value up to 0 mm for a smaller hump", () => {
    const [a, b] = fillSpan(-4);
    expect(a).toBe(0); expect(b).toBeCloseTo(200 / 3, 9);
  });
  it("fills from 0 mm up to the value for a bigger hump", () => {
    const [a, b] = fillSpan(2);
    expect(a).toBeCloseTo(200 / 3, 9); expect(b).toBe(100);
  });
  it("fills nothing at 0 mm", () => { const [a, b] = fillSpan(0); expect(a).toBe(b); });
});

describe("scanRange (#333 review)", () => {
  // The hero as showHead places it: the pivot at the centre, turned to the pose, the head at minus the centre. The
  // CC0 head stands about 1,4 to 1,85 m up; the clipping plane works in world space, so the span must be that height.
  const range: [number, number] = [1400, 1850], tip = new THREE.Vector3(0, 1650, 110);
  const center = new THREE.Vector3(0, tip.y + 8, tip.z - 100), pivot = new THREE.Group(), head = new THREE.Group();
  pivot.position.copy(center); pivot.rotation.set(0.02, -1.12, 0); head.position.copy(center).negate(); pivot.add(head);
  pivot.updateMatrixWorld(true);
  const worldY = (y: number, z = 0) => head.localToWorld(new THREE.Vector3(0, y, z)).y;
  it("covers the head's world height, chin to hair, with room for the band", () => {
    const [lo, hi] = scanRange(range);
    expect(lo).toBeLessThan(worldY(range[0], 0));
    expect(hi).toBeGreaterThan(worldY(range[1], 0));
    expect(hi - lo).toBeCloseTo(range[1] - range[0] + 8, 6);
  });
  it("starts the scan above the whole head and ends below it, so every part shows by the end", () => {
    const [lo, hi] = scanRange(range);
    expect(scanCut(0, lo, hi)).toBeGreaterThan(worldY(range[1], 0));
    expect(scanCut(SCAN_MS - 1, lo, hi)!).toBeLessThan(worldY(range[0] + 1, 0));
  });
});
