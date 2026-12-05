import { describe, expect, it } from "vitest";
import {
  analyse, angleYZ, lineAngleYZ, MEASURES, pointsAt, RAW, signedToLineYZ, summary,
  type LandmarksFile, type MeasureId, type Points, type RawId,
} from "./measure";
import type { Vec3 } from "./types";

const rad = (deg: number) => (deg * Math.PI) / 180;
const value = (id: MeasureId, p: Points) => MEASURES.find((m) => m.id === id)!.value(p);
const raw = (id: RawId, p: Points) => RAW.find((m) => m.id === id)!.value(p);

// A made-up profile where every measure has a round, hand-computed value (no real face).
const face: Points = {
  glabella: [0, 30, 0],
  nasion: [0, 24, 0],
  pronasale: [0, 0, 18], // 18 forward, 24 down: nose length 30
  alar_crease_left: [-15, -2, 0],
  alar_crease_right: [15, -2, 0], // midpoint z 0: tip projection 18, alar base 30
  columella: [0, -6, 10], // straight forward from subnasale
  subnasale: [0, -6, 0],
  labrale_superius: [0, -6 - 10 * Math.cos(rad(10)), -10 * Math.sin(rad(10))], // 100° from the columella ray
  pogonion: [0, -50, -2],
  alar_left: [-17, 0, 0],
  alar_right: [17, 0, 0],
  endocanthion_left: [-16, 26, 0],
  endocanthion_right: [16, 26, 0],
};

describe("angleYZ", () => {
  it("is 90 for rays up and forward", () => {
    expect(angleYZ([0, 0, 0], [0, 1, 0], [0, 0, 1])).toBeCloseTo(90, 9);
  });

  it("ignores X, so a side offset does not change the angle", () => {
    expect(angleYZ([0, 0, 0], [7, 1, 0], [-3, 0, 1])).toBeCloseTo(90, 9);
  });

  it("is the same whichever ray comes first, never above 180", () => {
    const b: Vec3 = [0, Math.cos(rad(150)), Math.sin(rad(150))];
    expect(angleYZ([0, 0, 0], [0, 1, 0], b)).toBeCloseTo(150, 9);
    expect(angleYZ([0, 0, 0], b, [0, 1, 0])).toBeCloseTo(150, 9);
  });
});

describe("lineAngleYZ", () => {
  it("gives the acute angle, whichever way each line is drawn", () => {
    const p1: Vec3 = [0, 0, 0], p2: Vec3 = [0, 10, 0];
    const q: Vec3 = [0, 10 * Math.cos(rad(30)), 10 * Math.sin(rad(30))];
    expect(lineAngleYZ(p1, p2, [0, 0, 0], q)).toBeCloseTo(30, 9);
    expect(lineAngleYZ(p2, p1, [0, 0, 0], q)).toBeCloseTo(30, 9);
  });
});

describe("signedToLineYZ", () => {
  it("is negative behind the line and positive in front, in either point order", () => {
    const a: Vec3 = [0, 10, 5], b: Vec3 = [0, -10, 5];
    expect(signedToLineYZ([0, 0, 2], a, b)).toBeCloseTo(-3, 9);
    expect(signedToLineYZ([0, 0, 2], b, a)).toBeCloseTo(-3, 9);
    expect(signedToLineYZ([0, 0, 7], a, b)).toBeCloseTo(2, 9);
  });
});

describe("pointsAt", () => {
  const file: LandmarksFile = { version: "1.0", units: "mm", points: {
    nasion: { index: 1, position: [9, 9, 9] }, pronasale: { index: 5, position: [0, 0, 0] } } };

  it("reads the moved position by index, not the stored position", () => {
    expect(pointsAt(file, [0, 0, 0, 1, 2, 3]).nasion).toEqual([1, 2, 3]);
  });

  it("leaves out a point whose index is past the mesh", () => {
    expect(pointsAt(file, [0, 0, 0, 1, 2, 3])).not.toHaveProperty("pronasale");
  });
});

describe("the measures on the made-up profile", () => {
  it.each<[MeasureId, number]>([
    ["nasofrontal", 180 - (Math.atan2(18, 24) * 180) / Math.PI], // straight up, then 36.87° off straight down
    ["nasolabial", 100],
    ["goode", 0.6],
    ["chin", -2],
    ["alarIntercanthal", 34 / 32],
    // The lip relative to the tip, on the tip-chin line's front normal (-20, 50) / |(50, 20)|: behind, so negative.
    ["eline", ((6 + 10 * Math.cos(rad(10))) * 20 - (18 + 10 * Math.sin(rad(10))) * 50) / Math.hypot(50, 20)],
  ])("%s", (id, expected) => {
    expect(value(id, face)).toBeCloseTo(expected, 6);
  });

  // cos = dot / lengths, worked by hand from the points above.
  it("nasomental is the angle at the tip between nasion and pogonion", () => {
    const cos = (24 * -50 + -18 * -20) / (30 * Math.hypot(50, 20)); // rays (24, -18) and (-50, -20)
    expect(value("nasomental", face)).toBeCloseTo((Math.acos(cos) * 180) / Math.PI, 6);
  });

  it("nasofacial is between glabella-pogonion and nasion-pronasale", () => {
    const cos = (-80 * -24 + -2 * 18) / (Math.hypot(80, 2) * 30); // lines (-80, -2) and (-24, 18)
    expect(value("nasofacial", face)).toBeCloseTo((Math.acos(cos) * 180) / Math.PI, 6);
  });

  it("raw: tip projection, nose length, alar base", () => {
    expect(raw("tipProjection", face)).toBeCloseTo(18, 9);
    expect(raw("noseLength", face)).toBeCloseTo(30, 9);
    expect(raw("alarBase", face)).toBeCloseTo(30, 9);
  });
});

describe("missing points", () => {
  it("give null, never 0", () => {
    const { pogonion: _, ...noChin } = face;
    expect(value("chin", noChin)).toBeNull();
    expect(value("goode", { pronasale: face.pronasale })).toBeNull();
  });

  it("leave the row out of the analysis", () => {
    const { pogonion: _, ...noChin } = face;
    const ids = analyse(noChin, face, "general").map((r) => r.id);
    expect(ids).not.toContain("chin");
    expect(ids).not.toContain("eline");
    expect(ids).toContain("nasolabial");
  });

  it("two eye corners on one spot leave the alar ratio out instead of showing infinity", () => {
    const flat = { ...face, endocanthion_right: face.endocanthion_left };
    expect(analyse(flat, flat, "general").map((r) => r.id)).not.toContain("alarIntercanthal");
  });
});

describe("analyse", () => {
  const row = (id: MeasureId, after: Points, set: "general" | "female" | "male" = "general") =>
    analyse(face, after, set).find((r) => r.id === id)!;
  const withLip = (deg: number): Points => ({ ...face, labrale_superius:
    [0, -6 - 10 * Math.cos(rad(deg - 90)), -10 * Math.sin(rad(deg - 90))] });

  it("uses the chosen band set", () => {
    expect(row("nasolabial", face, "general").range).toEqual([90, 105]);
    expect(row("nasolabial", face, "female").range).toEqual([100, 105]);
    expect(row("nasolabial", face, "male").inBand).toBe(false); // 100° is above 90-95
  });

  it("counts the band edges as inside", () => {
    expect(row("nasolabial", withLip(105)).inBand).toBe(true);
    expect(row("goode", face).inBand).toBe(true); // exactly 0.60
  });

  it("adds the calm note only past the wide threshold", () => {
    expect(row("nasolabial", withLip(119)).note).toBeNull();
    expect(row("nasolabial", withLip(121)).note).toBe("overRotated");
  });

  it("notes a low radix below 105°", () => {
    const low = { ...face, glabella: [0, 24 + 10 * Math.cos(rad(80)), 10 * Math.sin(rad(80))] as Vec3 };
    expect(row("nasofrontal", low).note).toBe("lowRadix");
  });
});

describe("summary", () => {
  it("counts in-band rows after and before", () => {
    const rows = analyse(face, face, "general");
    const inBand = rows.filter((r) => r.inBand).length;
    expect(summary(rows)).toEqual({ total: rows.length, after: inBand, before: inBand });
  });
});

