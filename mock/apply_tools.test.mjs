// Run: node --test mock/
// Expected numbers are worked out by hand in the comments, not taken from the code under test.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { applyTools, computeNormals, weldGroups } from './apply_tools.mjs';

const fixture = (name) => JSON.parse(readFileSync(new URL(`../shared/contracts/fixtures/${name}`, import.meta.url)));
const tools = fixture('tools_example.json').tools;
// The 17 fixture vertices are the 17 landmarks: vertex i sits at the landmark with index i (mm).
const lm = Object.values(fixture('landmarks_example.json').points).sort((a, b) => a.index - b.index);
const base = Float64Array.from(lm.flatMap((p) => p.position));

const at = (arr, i) => [arr[3 * i], arr[3 * i + 1], arr[3 * i + 2]];
const near = (actual, expected, label, eps = 1e-6) =>
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < eps, `${label}: got ${actual}, expected ${expected}`));
const rad = (deg) => (deg * Math.PI) / 180;

// Base positions used below: v3 [0,26,112], v4 [0,22,116], v5 [0,14,110], v6 [0,10,100].
test('tip_projection = 2 moves v4 by +2 mm and v3 by +0.8 mm in z (weights 1.0 and 0.4)', () => {
  const out = applyTools(base, tools, { tip_projection: 2 });
  near(at(out, 4), [0, 22, 118], 'v4');
  near(at(out, 3), [0, 26, 112.8], 'v3');
  near(at(out, 5), [0, 14, 111.2], 'v5 (weight 0.6 gives 1.2)');
});

test('vertices not listed in indices do not move', () => {
  const out = applyTools(base, tools, { tip_projection: 2, tip_rotation: 90 });
  for (const i of [0, 1, 2, 7, 8, 16]) near(at(out, i), at(base, i), `v${i}`);
});

test('a value of 0, or no value, changes nothing and base is never modified', () => {
  const copy = Float64Array.from(base);
  near(applyTools(base, tools, {}), base, 'empty values');
  near(applyTools(base, tools, { tip_projection: 0, tip_rotation: 0 }), base, 'zero values');
  applyTools(base, tools, { tip_projection: 4 });
  near(base, copy, 'base');
});

// Rotation about -x through pivot (0,30,100) (positive = tip up, ML_INTERFACE §5): (y,z) offset (a,b) becomes (a cos + b sin, b cos - a sin).
test('tip_rotation = 90 deg turns v4 (weight 1) up about the pivot to [0,46,108]', () => {
  // offset (-8,16) -> (16,8) -> position (30+16, 100+8)
  near(at(applyTools(base, tools, { tip_rotation: 90 }), 4), [0, 46, 108], 'v4');
});

test('tip_rotation = 90 deg turns v5 (weight 1) to [0,40,116]', () => {
  // offset (-16,10) -> (10,16) -> position (40, 116)
  near(at(applyTools(base, tools, { tip_rotation: 90 }), 5), [0, 40, 116], 'v5');
});

test('weight 0.5 halves the angle: v3 turns 45 deg to [0, 30+4*sqrt2, 100+8*sqrt2]', () => {
  // offset (-4,12); cos45 = sin45 = sqrt2/2: (-4+12)*sqrt2/2 = 4*sqrt2, (12+4)*sqrt2/2 = 8*sqrt2
  near(at(applyTools(base, tools, { tip_rotation: 90 }), 3), [0, 30 + 4 * Math.SQRT2, 100 + 8 * Math.SQRT2], 'v3');
});

test('weight 0.3 turns v6 by 27 deg; it stays at its distance from the pivot and keeps x', () => {
  // offset (-20,0): y = 30 - 20 cos27, z = 100 + 20 sin27
  const expected = [0, 30 - 20 * Math.cos(rad(27)), 100 + 20 * Math.sin(rad(27))];
  near(at(applyTools(base, tools, { tip_rotation: 90 }), 6), expected, 'v6');
});

test('two tools add their deltas from the base position, not one after the other', () => {
  const out = applyTools(base, tools, { tip_projection: 2, tip_rotation: 90 });
  // v4: base [0,22,116] + [0,0,2] + rotation delta [0,24,-8] = [0,46,110].
  // Rotating the already moved point instead would give [0,48,108].
  near(at(out, 4), [0, 46, 110], 'v4');
  // v3: y = 30 + 4*sqrt2 from the rotation alone, z = 100 + 8*sqrt2 + 0.8 from rotation plus projection.
  near(at(out, 3), [0, 30 + 4 * Math.SQRT2, 100 + 8 * Math.SQRT2 + 0.8], 'v3');
});

test('the order of the tools does not change the result', () => {
  const values = { tip_projection: -3.5, tip_rotation: 12 };
  near(applyTools(base, [...tools].reverse(), values), applyTools(base, tools, values), 'reversed');
});

const rot = (axis, pivot, weight = 1) => ({
  id: 'tip_rotation', kind: 'rotate', indices: [0], weights: [weight], axis, pivot,
});
const turn = (p, t, value) => at(applyTools(Float64Array.from(p), [t], { tip_rotation: value }), 0);

test('rotate is right handed: +90 about z takes +x to +y, about y takes +x to -z', () => {
  near(turn([1, 0, 0], rot([0, 0, 1], [0, 0, 0]), 90), [0, 1, 0], 'about z');
  near(turn([1, 0, 0], rot([0, 1, 0], [0, 0, 0]), 90), [0, 0, -1], 'about y');
});

test('a negative value turns the other way, and the axis need not be a unit vector', () => {
  near(turn([1, 0, 0], rot([0, 0, 5], [0, 0, 0]), -90), [0, -1, 0], 'axis [0,0,5], -90');
});

test('rotation is about the pivot: 180 deg about z through (2,1,0) takes (3,1,0) to (1,1,0)', () => {
  near(turn([3, 1, 0], rot([0, 0, 1], [2, 1, 0]), 180), [1, 1, 0], 'pivot');
});

test('weight 0.5 with 90 deg turns (1,0,0) 45 deg about z', () => {
  near(turn([1, 0, 0], rot([0, 0, 1], [0, 0, 0], 0.5), 90), [Math.SQRT1_2, Math.SQRT1_2, 0], '45 deg');
});

test('displace delta is value * weight * vector: -3 * 0.5 * (2,0,-1) = (-3,0,1.5)', () => {
  const t = { id: 'tip_width', kind: 'displace', indices: [0], weights: [0.5], vectors: [[2, 0, -1]] };
  near(at(applyTools(Float64Array.of(10, 10, 10), [t], { tip_width: -3 }), 0), [7, 10, 11.5], 'displace');
});

test('normals: a counter-clockwise triangle in the XY plane faces +z', () => {
  const pos = Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0);
  near(computeNormals(pos, [0, 1, 2], Uint32Array.of(0, 1, 2)).slice(0, 3), [0, 0, 1], 'n0');
});

test('normals are shared by vertices at the same position (UV seam), halfway between the faces', () => {
  // Triangle A (v0 v1 v2) faces +z. Triangle B (v3 v4 v5) faces +y. v3 repeats v0's position, v5 repeats v1's.
  const pos = Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0);
  const group = weldGroups(pos);
  assert.equal(group[0], group[3]);
  const n = computeNormals(pos, [0, 1, 2, 3, 4, 5], group);
  near(at(n, 0), [0, Math.SQRT1_2, Math.SQRT1_2], 'v0');
  near(at(n, 3), at(n, 0), 'v3 equals v0');
});
