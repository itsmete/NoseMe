// İyileştir's search (DECISIONS row 30) on an invented profile: three landmarks for the nasolabial angle and a
// tool that lifts the columella. Expected angles are worked out from the points, not from the code.
import { describe, expect, it } from "vitest";
import { DORSUM, dorsalRise, glideAt, glideEase, idealValues, landmarkHead, menuKey, snapValues } from "./improve";
import { type LandmarksFile, MEASURES, pointsAt } from "./measure";
import { applyTools } from "./tools";
import type { Tool, Vec3 } from "./types";

// Vertices: 0 subnasale (0,0,0), 1 columella (0,2,10), 2 labrale superius (0,−10,1), 3 a cheek far away.
// The angle at the subnasale is acos(((2)(−10) + (10)(1)) / (√104 · √101)) = 95,6°: in Genel (90–105), not in Kadın (100–105) or Erkek (90–95).
const base = [0, 0, 0, 0, 2, 10, 0, -10, 1, 50, 0, 0];
const file: LandmarksFile = { version: "1.0", units: "mm", points: {
  subnasale: { index: 0, position: [0, 0, 0] }, columella: { index: 1, position: [0, 2, 10] }, labrale_superius: { index: 2, position: [0, -10, 1] } } };
const tool = (id: string, indices: number[], vectors: Vec3[]): Tool => ({ id, label: { tr: id }, level: "core", unit: "mm", min: -5, max: 5, step: 0.1,
  default: 0, reference_view: "right90", symmetric: true, kind: "displace", indices, weights: indices.map(() => 1), vectors });
const lift = tool("lift", [1], [[0, 1, 0]]); // + raises the columella 1 mm per mm
const cheek = tool("cheek", [3], [[1, 0, 0]]); // moves no landmark
const angle = (v: Record<string, number>) => MEASURES.find((m) => m.id === "nasolabial")!.value(pointsAt(file, applyTools(base, [lift, cheek], v)))!;

describe("İyileştir: the values that bring the measures into a band (#332)", () => {
  it("keeps only the landmark vertices, and the tools move them as on the whole head", () => {
    const lh = landmarkHead(base, [lift, cheek], file);
    expect(lh.base.length).toBe(9);
    expect(lh.tools[1]!.indices).toEqual([]); // the cheek is gone
    const sub = applyTools(lh.base, lh.tools, { lift: 2 });
    expect(pointsAt(lh.file, sub).columella).toEqual([0, 4, 10]);
  });

  it("measures the dorsum's rise above the nasion–tip line, toward the front", () => {
    // nasion (0,30,0), tip (0,0,20); a dorsum point 1 mm out from the middle of that line along its front normal.
    const n = [0, 30, 0], t = [0, 0, 20], len = Math.hypot(20, 30), out = [30 / len, 20 / len]; // (z, y) normal toward +z
    const d = [0, 15 + out[1]!, 10 + out[0]!];
    expect(dorsalRise([...n, ...t, ...d], 0, 1, [2])).toBeCloseTo(1, 6);
    expect(dorsalRise([...n, ...t], 0, 1, [])).toBe(0);
  });

  it("finds the front from the ears, so a head facing −z measures the same rise (design #1102)", () => {
    const n = [0, 30, 0], t = [0, 0, 20], len = Math.hypot(20, 30), out = [30 / len, 20 / len];
    const d = [0, 15 + out[1]!, 10 + out[0]!], ear = [70, 10, -90];
    const flip = (p: number[]) => [p[0]!, p[1]!, -p[2]!];
    expect(dorsalRise([...n, ...t, ...d, ...ear], 0, 1, [2], [3])).toBeCloseTo(1, 6);
    expect(dorsalRise([...flip(n), ...flip(t), ...flip(d), ...flip(ear)], 0, 1, [2], [3])).toBeCloseTo(1, 6);
  });

  it("never raises the hump tool above where it was, even when a measure would like it higher (design #1102)", () => {
    const hump = { ...lift, id: "dorsal_hump" }; // raising it would bring Kadın's angle into band
    const r = idealValues(base, [hump, cheek], file, { dorsal_hump: 0, cheek: 0 }, "female");
    expect(r.values.dorsal_hump).toBeLessThanOrEqual(0);
    const lowered = idealValues(base, [hump, cheek], file, { dorsal_hump: -1, cheek: 0 }, "female");
    expect(lowered.values.dorsal_hump).toBeLessThanOrEqual(-1);
  });

  it("never lengthens the nose or drops the columella, even when Kadın's angle would like it (MC, 6 Dec)", () => {
    for (const id of ["nose_length", "columella_show"]) {
      const r = idealValues(base, [{ ...lift, id }, cheek], file, { [id]: 0, cheek: 0 }, "female"); // lifting would bring it into band
      expect(r.values[id]).toBeLessThanOrEqual(0);
      expect(r.changed).toBe(false);
    }
  });

  it("never turns the tip down, even when Erkek's angle would like it (MC, 6 Dec)", () => {
    const r = idealValues(base, [{ ...lift, id: "tip_rotation" }, cheek], file, { tip_rotation: 0, cheek: 0 }, "male");
    expect(r.values.tip_rotation).toBeGreaterThanOrEqual(0);
  });

  it("does not aim at the chin, which is not the nose's to fix", () => {
    const withChin: LandmarksFile = { ...file, points: { ...file.points, nasion: { index: 3, position: [50, 0, 0] }, pogonion: { index: 0, position: [0, 0, 0] } } };
    expect(idealValues(base, [lift, cheek], withChin, { lift: 0, cheek: 0 }, "general").total).toBe(1); // the nasolabial angle only
  });

  // Nasofrontal out of reach: nasion (0,30,0), glabella (0,60,4), tip (0,0,20): 138,7°, and 132,4° at radix +2 (115–130).
  const far = [...base, 0, 30, 0, 0, 60, 4, 0, 0, 20];
  const farFile: LandmarksFile = { ...file, points: { ...file.points,
    nasion: { index: 4, position: [0, 30, 0] }, glabella: { index: 5, position: [0, 60, 4] }, pronasale: { index: 6, position: [0, 0, 20] } } };
  const radix = { ...tool("radix", [4], [[0, 0, -1]]), min: -2, max: 2 };
  const nasofrontal = (v: Record<string, number>) => MEASURES.find((m) => m.id === "nasofrontal")!.value(pointsAt(farFile, applyTools(far, [lift, radix, cheek], v)))!;

  it("leaves a tool where it was when its measure stays out of band anyway", () => {
    expect(nasofrontal({})).toBeCloseTo(138.7, 1);
    expect(nasofrontal({ radix: 2 })).toBeCloseTo(132.4, 1); // the most it can do: still out of band
    const r = idealValues(far, [lift, radix, cheek], farFile, { lift: 0, radix: 0, cheek: 0 }, "female");
    expect(r.values.radix).toBe(0);
    expect(angle(r.values)).toBeGreaterThanOrEqual(100); // the columella still goes into Kadın's band
  });

  it("changes nothing when the only measure out of band is out of reach", () => {
    const r = idealValues(far, [lift, radix, cheek], farFile, { lift: 0, radix: 0, cheek: 0 }, "general"); // 95,6° is in Genel
    expect(r.changed).toBe(false);
    expect(r.after).toBe(r.before);
  });


  it("never pushes a measure further out of its band, even to bring another one in", () => {
    // Lifting the columella (Kadın wants it) also moves the nasion forward, opening a nasofrontal already above band.
    const both: Tool = { ...tool("both", [1, 4], [[0, 1, 0], [0, 0, 1]]) };
    const nf = (v: Record<string, number>) => MEASURES.find((m) => m.id === "nasofrontal")!.value(pointsAt(farFile, applyTools(far, [both, cheek], v)))!;
    expect(nf({ both: 1 })).toBeGreaterThan(nf({})); // a lift would open it further
    const r = idealValues(far, [both, cheek], farFile, { both: 0, cheek: 0 }, "female");
    expect(nf(r.values)).toBeLessThanOrEqual(nf({}) + 1e-6);
  });

  it("never ends with fewer in band, answers the same every time, and changes nothing on a second click (main-rev1 on #479)", () => {
    for (const band of ["female", "male", "general"] as const)
      for (const at of [-2, 0, 0.7, 2]) {
        const r = idealValues(far, [lift, radix, cheek], farFile, { lift: at, radix: at, cheek: 0 }, band);
        expect(r.after).toBeGreaterThanOrEqual(r.before);
        expect(idealValues(far, [lift, radix, cheek], farFile, { lift: at, radix: at, cheek: 0 }, band)).toEqual(r);
        expect(idealValues(far, [lift, radix, cheek], farFile, r.values, band).changed).toBe(false);
      }
  });

  it("never projects the tip further while Goode is not below its band (main #1436)", () =>
    expect(idealValues(base, [{ ...lift, id: "tip_projection" }, cheek], file, { tip_projection: 0, cheek: 0 }, "female").values.tip_projection).toBeLessThanOrEqual(0));

  it("projects an under-projected tip only as far as Goode's band needs (main #1436)", () => {
    // nasion (0,30,0), tip (0,0,20), alar creases at z 2: Goode 18 / √1300 = 0,50 (band 0,55–0,60); tip +3: 0,556.
    const g = [0, 30, 0, 0, 0, 20, -10, 0, 2, 10, 0, 2];
    const gFile: LandmarksFile = { version: "1.0", units: "mm", points: { nasion: { index: 0, position: [0, 30, 0] },
      pronasale: { index: 1, position: [0, 0, 20] }, alar_crease_left: { index: 2, position: [-10, 0, 2] }, alar_crease_right: { index: 3, position: [10, 0, 2] } } };
    const proj = { ...tool("tip_projection", [1], [[0, 0, 1]]), min: -4, max: 4 };
    const goode = (v: Record<string, number>) => MEASURES.find((m) => m.id === "goode")!.value(pointsAt(gFile, applyTools(g, [proj], v)))!;
    expect(goode({})).toBeCloseTo(0.499, 3);
    const r = idealValues(g, [proj], gFile, { tip_projection: 0 }, "general");
    expect(goode(r.values)).toBeGreaterThanOrEqual(0.55);
    expect(r.values.tip_projection).toBeLessThanOrEqual(3.5); // just into the band, not to the tool's end
    expect(idealValues(g, [proj], gFile, r.values, "general").changed).toBe(false);
  });

  // A dorsum point 3 mm in front of the nasion (0,30,0) – tip (0,0,20) line; dorsal_hump pushes it back 1 mm per mm,
  // radix_height moves the nasion forward, which only makes the rise read lower.
  const L = Math.hypot(20, 30), nz = 30 / L, ny = 20 / L;
  const humpBase = [0, 30, 0, 0, 0, 20, 0, 15 + 3 * ny, 10 + 3 * nz];
  const humpFile: LandmarksFile = { version: "1.0", units: "mm", points: { nasion: { index: 0, position: [0, 30, 0] }, pronasale: { index: 1, position: [0, 0, 20] } } };
  const humpTool: Tool = { ...tool("dorsal_hump", [2], [[0, ny, nz]]), weights: [1] };
  const radixFwd: Tool = { ...tool("radix_height", [0], [[0, 0, -1]]) };

  it("lowers a hump with the hump tool, not by moving the line it is read from", () => {
    const r = idealValues(humpBase, [humpTool, radixFwd], humpFile, { dorsal_hump: 0, radix_height: 0 }, "general");
    expect(r.values.dorsal_hump).toBeLessThanOrEqual(-2.7); // the rise ends at or below Genel's aim (0,275 mm)
    expect(r.values.radix_height).toBe(0);
    expect(idealValues(humpBase, [humpTool, radixFwd], humpFile, r.values, "general").changed).toBe(false);
  });

  it("finds the dorsum on a head that is not centred on x = 0", () => {
    const shift = humpBase.map((c, i) => (i % 3 === 0 ? c + 5 : c)); // the whole head 5 mm to the side
    const file5: LandmarksFile = { ...humpFile, points: { nasion: { index: 0, position: [5, 30, 0] }, pronasale: { index: 1, position: [5, 0, 20] } } };
    expect(idealValues(shift, [humpTool, radixFwd], file5, { dorsal_hump: 0, radix_height: 0 }, "general").values.dorsal_hump).toBeLessThanOrEqual(-2.7);
  });

  // A supratip bump: the hump point flat on the line, and a point at 85 % toward the tip 1 mm in front of it, which
  // supratip_break pushes back 1 mm per mm (its + deepens the supratip break).
  const supBase = [0, 30, 0, 0, 0, 20, 0, 15, 10, 0, 4.5 + ny, 17 + nz];
  const supTool: Tool = { ...tool("supratip_break", [3], [[0, -ny, -nz]]), min: -2, max: 2 };
  const flatHump: Tool = { ...tool("dorsal_hump", [2], [[0, ny, nz]]) };

  it("lowers a bump just above the tip with supratip_break, which İyileştir never turns the other way", () => {
    const r = idealValues(supBase, [flatHump, supTool], humpFile, { dorsal_hump: 0, supratip_break: 0 }, "general");
    expect(r.values.supratip_break).toBeGreaterThanOrEqual(1.5); // from 1 mm above the line to Genel's slight break (−0,5 mm)
    expect(r.values.dorsal_hump).toBe(0); // the hump was flat already
    expect(idealValues(supBase, [flatHump, supTool], humpFile, r.values, "general").changed).toBe(false);
  });

  it("does not round an off-grid start up past it (#427 review)", () => {
    const hump = { ...lift, id: "dorsal_hump" };
    for (const band of ["female", "male", "general"] as const)
      for (const at of [-0.04, 0.06]) expect(idealValues(base, [hump, cheek], file, { dorsal_hump: at, cheek: 0 }, band).values.dorsal_hump).toBeLessThanOrEqual(at);
  });

  it("lifts the columella into the Kadın band (100–105°)", () => {
    expect(angle({})).toBeCloseTo(95.6, 1);
    const r = idealValues(base, [lift, cheek], file, { lift: 0, cheek: 0 }, "female");
    expect([r.before, r.after, r.total, r.changed]).toEqual([0, 1, 1, true]);
    expect(angle(r.values)).toBeGreaterThanOrEqual(100);
    expect(angle(r.values)).toBeLessThanOrEqual(105);
  });

  it("lowers it into the Erkek band (90–95°)", () => {
    const r = idealValues(base, [lift, cheek], file, { lift: 0, cheek: 0 }, "male");
    expect(r.values.lift).toBeLessThan(0);
    expect(angle(r.values)).toBeLessThanOrEqual(95);
    expect(r.after).toBe(1);
  });

  it("aims inside the edges, on the tool's step grid", () => {
    const r = idealValues(base, [lift, cheek], file, { lift: 0, cheek: 0 }, "female");
    expect(angle(r.values)).toBeGreaterThan(100.5);
    expect(Math.abs(r.values.lift! * 10 - Math.round(r.values.lift! * 10))).toBeLessThan(1e-9);
  });

  it("leaves a tool that moves no measure where it was", () => {
    const r = idealValues(base, [lift, cheek], file, { lift: 0, cheek: 2.3 }, "female");
    expect(r.values.cheek).toBe(2.3);
  });

  it("changes nothing when every measure is already in band", () => {
    const r = idealValues(base, [lift, cheek], file, { lift: 0, cheek: 0 }, "general");
    expect([r.changed, r.before, r.after]).toEqual([false, 1, 1]);
  });

  it("uses the design's dorsal bands", () => expect(DORSUM).toEqual({ general: [-1, 0.5], female: [-1.5, 0], male: [-0.5, 1] }));
});

describe("İyileştir in the editor (#332, #337)", () => {
  it("glides from the current values to the found ones, ending exactly on them", () => {
    expect(glideAt({ a: 0, b: 2 }, { a: 1, b: 0 }, 0.5)).toEqual({ a: 0.5, b: 1 });
    expect(glideAt({ a: 0.3 }, { a: 1.1 }, 1)).toEqual({ a: 1.1 });
  });
  it("eases out over 650 ms, and is there at once under reduced motion", () => {
    expect(glideEase(0, false)).toBe(0);
    expect(glideEase(325, false)).toBeCloseTo(0.875, 6); // 1 − 0,5³
    expect(glideEase(900, false)).toBe(1);
    expect(glideEase(0, true)).toBe(1);
  });
  it("moves through the menu with the arrow keys, wrapping, and jumps with Home and End", () => {
    expect([menuKey("ArrowDown", 2, 3), menuKey("ArrowUp", 0, 3), menuKey("Home", 2, 3), menuKey("End", 0, 3), menuKey("a", 1, 3)]).toEqual([0, 2, 0, 2, null]);
  });
});

describe("a glide stopped by hand (#345 review)", () => {
  it("leaves every tool on its own grid, never between steps", () => {
    expect(snapValues([lift, cheek], { lift: 0.6585806426758134, cheek: -2.04 })).toEqual({ lift: 0.7, cheek: -2 });
    expect(snapValues([lift], {})).toEqual({ lift: 0 });
  });
});
