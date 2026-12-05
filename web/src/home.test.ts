import { describe, expect, it } from "vitest";
import { curtainSpan, demoChange, fillSpan, frameDue, HUMP, mmLabel, onGrid, pressed, prints, SCAN_MS, scanCut, shownValue, STEP_YAWS, sweep } from "./home-head";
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

describe("demoChange", () => {
  // A profile in mm: the nose tip, nasion, subnasale, a dorsum point 42 % from nasion to tip, the back of the head.
  const mm = [0, 0, 100, 0, 30, 80, 0, -15, 85, 0, 17.4, 88.4, 0, 0, -100];
  const out = demoChange(mm);
  const moved = (i: number) => Math.hypot(out[3 * i]! - mm[3 * i]!, out[3 * i + 1]! - mm[3 * i + 1]!, out[3 * i + 2]! - mm[3 * i + 2]!);
  it("moves the dorsum into the face by about the 3,4 mm hump", () => {
    expect(moved(3)).toBeCloseTo(3.4, 0);
    expect(out[11]).toBeLessThan(88.4);
  });
  it("turns the tip up 8 degrees about a point behind the subnasale and brings it 1 mm forward", () => {
    const a = (8 * Math.PI) / 180, y = 0 - -11, z = 100 - 79; // the pivot sits at (0, -15 + 4, 85 - 6)
    expect(out[1]).toBeCloseTo(y * Math.cos(a) + z * Math.sin(a) - y, 6);
    expect(out[2]).toBeCloseTo(79 - y * Math.sin(a) + z * Math.cos(a) + 1, 6);
  });
  it("leaves the back of the head where it is", () => [0, 0, -100].forEach((v, i) => expect(out[12 + i]).toBeCloseTo(v, 9)));
  it("does not change its input", () => expect(mm[11]).toBe(88.4));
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
