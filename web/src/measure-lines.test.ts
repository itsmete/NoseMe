import { describe, expect, it } from "vitest";
import { facing, marks } from "./measure-lines";
import type { Points } from "./measure";

describe("facing", () => {
  it("is profile when the camera looks along X, either way", () => {
    expect(facing({ x: -1, y: 0, z: 0 })).toBe("profile");
    expect(facing({ x: 0.9, y: 0.1, z: -0.3 })).toBe("profile");
  });

  it("is front for the front, three-quarter and below views", () => {
    expect(facing({ x: 0, y: 0, z: -1 })).toBe("front");
    expect(facing({ x: 0.6, y: 0, z: -0.7 })).toBe("front"); // three-quarter, more front than side
    expect(facing({ x: 0, y: 0.9, z: -0.3 })).toBe("front"); // from below
  });
});

// Made-up points, no real face.
const p: Points = {
  glabella: [0, 10, 0], nasion: [0, 0, 0], pronasale: [0, -10, 10],
  columella: [0, -12, 8], subnasale: [0, -14, 0], labrale_superius: [0, -24, 0],
  alar_left: [-16, -12, 0], alar_right: [16, -12, 0],
  endocanthion_left: [-15, 2, -5], endocanthion_right: [15, 2, -5],
};

describe("marks", () => {
  it("draws the two angles from the side, the vertex in the middle, labelled at the vertex", () => {
    const m = marks(p, "profile");
    expect(m.map((x) => x.id)).toEqual(["nasofrontal", "nasolabial"]);
    expect(m[0].path).toEqual([p.glabella, p.nasion, p.pronasale]);
    expect(m[0].label).toEqual({ at: p.nasion, text: "135,0°" });
  });

  it("draws the alar and eye-corner widths from the front, labelled at the middle in mm", () => {
    const m = marks(p, "front");
    expect(m.map((x) => x.id)).toEqual(["alar", "intercanthal"]);
    expect(m[0].label).toEqual({ at: [0, -12, 0], text: "32,0 mm" });
    expect(m[1].label.text).toBe("30,0 mm");
  });

  it("drops a line whose point is missing, and keeps the others", () => {
    const { subnasale: _, ...rest } = p;
    expect(marks(rest, "profile").map((x) => x.id)).toEqual(["nasofrontal"]);
  });
});
