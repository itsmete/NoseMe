// Expected numbers are worked out by hand in the comments, not taken from the code under test.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { applyTools, computeNormals, normalPlan, partialNormals, rotate, weldGroups } from "./tools";
import type { Tool, ToolsFile, Vec3 } from "./types";

const fixture = (name: string) =>
  JSON.parse(readFileSync(new URL(`../../shared/contracts/fixtures/${name}`, import.meta.url), "utf8"));
// tip_projection only: #26 flips the axis of the fixture's tip_rotation, so rotation tests use their own tools.
const projection = (fixture("tools_example.json") as ToolsFile).tools.filter((t) => t.id === "tip_projection");
// The 17 fixture vertices are the 17 landmarks: vertex i sits at the landmark with index i.
const points = Object.values(fixture("landmarks_example.json").points) as { index: number; position: Vec3 }[];
const base = Float64Array.from(points.sort((a, b) => a.index - b.index).flatMap((p) => p.position));

const at = (a: ArrayLike<number>, i: number): Vec3 => [a[3 * i], a[3 * i + 1], a[3 * i + 2]];
// 9 digits for positions (Float64); normals are Float32, so they get 6.
const near = (got: ArrayLike<number>, want: ArrayLike<number>, digits = 9) =>
  Array.from(want).forEach((w, i) => expect(got[i]).toBeCloseTo(w, digits));

const rot = (axis: Vec3, pivot: Vec3, weights = [1], indices = [0]): Tool => ({
  id: "tip_rotation", label: { tr: "" }, level: "core", unit: "deg", min: -15, max: 15, step: 0.5, default: 0,
  reference_view: "right90", symmetric: true, kind: "rotate", indices, weights, axis, pivot,
});
const move = (vectors: Vec3[], weights: number[], indices: number[]): Tool => ({
  ...rot([1, 0, 0], [0, 0, 0], weights, indices), id: "tip_width", unit: "mm", kind: "displace", vectors,
});
const turn = (p: Vec3, tool: Tool, value: number) => at(applyTools(p, [tool], { tip_rotation: value }), 0);

describe("applyTools: displace", () => {
  it("moves each vertex by value * weight * vector: tip_projection 2 gives v4 +2, v3 +0.8, v5 +1.2 in z", () => {
    const out = applyTools(base, projection, { tip_projection: 2 });
    near(at(out, 4), [0, 22, 118]);
    near(at(out, 3), [0, 26, 112.8]);
    near(at(out, 5), [0, 14, 111.2]);
  });

  it("uses every component of the vector: -3 * 0.5 * (2, 0, -1) = (-3, 0, 1.5)", () => {
    const out = applyTools([10, 10, 10], [move([[2, 0, -1]], [0.5], [0])], { tip_width: -3 });
    near(out, [7, 10, 11.5]);
  });

  it("a symmetric width tool with half vectors on each side changes the width by exactly value mm", () => {
    // Left vertex at x=+6 moves +0.5*2 = +1, right at x=-6 moves -1: width 12 -> 14.
    const out = applyTools([6, 0, 0, -6, 0, 0], [move([[0.5, 0, 0], [-0.5, 0, 0]], [1, 1], [0, 1])], { tip_width: 2 });
    expect(out[0] - out[3]).toBeCloseTo(14, 9);
  });
});

describe("applyTools: what does not move", () => {
  it("leaves vertices outside the tool's indices where they are", () => {
    const out = applyTools(base, projection, { tip_projection: 4 });
    for (const i of [0, 1, 2, 6, 7, 16]) near(at(out, i), at(base, i));
  });

  it("changes nothing for a value of 0 or a missing value, and never changes base", () => {
    const copy = Float64Array.from(base);
    near(applyTools(base, projection, {}), base);
    near(applyTools(base, projection, { tip_projection: 0 }), base);
    applyTools(base, projection, { tip_projection: 4 });
    near(base, copy);
  });

  it("starts again from base when the out buffer is reused, so an old value leaves nothing behind", () => {
    const out = applyTools(base, projection, { tip_projection: 4 });
    applyTools(base, projection, { tip_projection: 1 }, out);
    near(at(out, 4), [0, 22, 117]);
    applyTools(base, projection, {}, out);
    near(out, base);
  });
});

describe("applyTools: rotate", () => {
  it("is right-handed: +90 about z takes +x to +y, about y takes +x to -z", () => {
    near(turn([1, 0, 0], rot([0, 0, 1], [0, 0, 0]), 90), [0, 1, 0]);
    near(turn([1, 0, 0], rot([0, 1, 0], [0, 0, 0]), 90), [0, 0, -1]);
  });

  it("turns the other way for a negative value, with an axis that is not a unit vector", () => {
    near(turn([1, 0, 0], rot([0, 0, 5], [0, 0, 0]), -90), [0, -1, 0]);
  });

  it("turns about the pivot: 180 about z through (2,1,0) takes (3,1,0) to (1,1,0)", () => {
    near(turn([3, 1, 0], rot([0, 0, 1], [2, 1, 0]), 180), [1, 1, 0]);
  });

  it("scales the angle by the weight: weight 0.5 at 90 turns (1,0,0) by 45 degrees", () => {
    near(turn([1, 0, 0], rot([0, 0, 1], [0, 0, 0], [0.5]), 90), [Math.SQRT1_2, Math.SQRT1_2, 0]);
  });

  it("lifts the tip about -X through (0,30,100): +90 takes (0,22,116) to (0,46,108)", () => {
    // Offset (y,z) = (-8,16). About -x, (a,b) -> (a cos + b sin, b cos - a sin) = (16, 8).
    near(turn([0, 22, 116], rot([-1, 0, 0], [0, 30, 100]), 90), [0, 46, 108]);
  });

  it("keeps the distance to the pivot: 27 degrees about x takes (0,10,100) to (0, 30-20cos27, 100-20sin27)", () => {
    // Offset (y,z) = (-20,0) about +x: (a cos, a sin).
    const r = (27 * Math.PI) / 180;
    near(turn([0, 10, 100], rot([1, 0, 0], [0, 30, 100]), 27), [0, 30 - 20 * Math.cos(r), 100 - 20 * Math.sin(r)]);
  });

  it("rotate() alone returns the same point for 0 degrees", () => {
    near(rotate([1, 2, 3], [0, 1, 0], 0), [1, 2, 3]);
  });
});

describe("applyTools: several tools", () => {
  const both = [move([[0, 0, 1]], [1], [0]), rot([-1, 0, 0], [0, 30, 100])];
  const values = { tip_width: 2, tip_rotation: 90 };

  it("adds every delta from the base position, not one tool after the other", () => {
    // (0,22,116): +2 in z, plus the rotation delta (0,46,108) - (0,22,116) = (0,24,-8) -> (0,46,110).
    // Rotating the already moved point (0,22,118) instead would give (0,48,108).
    near(applyTools([0, 22, 116], both, values), [0, 46, 110]);
  });

  it("gives the same result in any tool order", () => {
    near(applyTools([0, 22, 116], [...both].reverse(), values), applyTools([0, 22, 116], both, values));
  });
});

describe("normals", () => {
  it("a counter-clockwise triangle in the XY plane faces +z", () => {
    const pos = [0, 0, 0, 1, 0, 0, 0, 1, 0];
    near(computeNormals(pos, [0, 1, 2], Uint32Array.of(0, 1, 2)).slice(0, 3), [0, 0, 1]);
  });

  it("vertices at the same position (a UV seam) share one normal, halfway between their faces", () => {
    // Triangle A (v0 v1 v2) faces +z, B (v3 v4 v5) faces +y. v3 repeats v0, v5 repeats v1.
    const pos = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0];
    const group = weldGroups(pos);
    expect(group[3]).toBe(group[0]);
    expect(group[5]).toBe(group[1]);
    const n = computeNormals(pos, [0, 1, 2, 3, 4, 5], group);
    near(at(n, 0), [0, Math.SQRT1_2, Math.SQRT1_2], 6);
    near(at(n, 3), at(n, 0));
  });

  it("weldGroups keeps points 0.01 mm apart separate and joins points closer than 0.005 mm", () => {
    const g = weldGroups([0, 0, 0, 0.001, 0, 0, 0.01, 0, 0]);
    expect(g[1]).toBe(g[0]);
    expect(g[2]).not.toBe(g[0]);
  });

  it("follows the mesh after tools: a reused out buffer holds the new normals only", () => {
    const pos = [0, 0, 0, 1, 0, 0, 0, 1, 0];
    const group = weldGroups(pos);
    const out = computeNormals(pos, [0, 1, 2], group);
    computeNormals(pos, [0, 2, 1], group, out); // reversed winding faces -z
    near(out.slice(0, 3), [0, 0, -1]);
  });
});

describe("partial normals (design #416)", () => {
  it("give the same normals as the full pass when only the planned vertices move", () => {
    // A 4×4 grid of vertices (two triangles per cell), with a seam: vertex 16 sits on vertex 5 and is welded to it.
    const pts: number[] = [];
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) pts.push(x * 10, y * 10, Math.sin(x + y));
    pts.push(pts[15]!, pts[16]!, pts[17]!);
    const index: number[] = [];
    for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) {
      const a = y * 4 + x, b = a + 1, c = a + 4, d = c + 1;
      index.push(a === 5 && x === 1 && y === 1 ? 16 : a, b, c, b, d, c);
    }
    const base = Float64Array.from(pts), group = weldGroups(base);
    const out = computeNormals(base, index, group);
    const moved = Float64Array.from(base);
    for (const v of [5, 16]) moved[3 * v + 2] += 4; // the welded pair moves together
    const plan = normalPlan(index, group, [5, 16]);
    expect(plan.faces.length).toBeLessThan(index.length / 3);
    const full = computeNormals(moved, index, group);
    const part = partialNormals(moved, index, group, plan, Float32Array.from(out));
    for (let i = 0; i < full.length; i++) expect(part[i]).toBeCloseTo(full[i]!, 6);
  });
});
