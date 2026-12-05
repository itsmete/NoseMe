// docs/ML_INTERFACE.md section 4: apply the nose tools to the base mesh, then recompute normals.
// TypeScript port of the reference mock/apply_tools.mjs. Positions are flat [x0, y0, z0, x1, ...] in mm.
// No three.js here, so it runs under vitest and can be checked against the golden fixtures of issue 10.
import type { Tool, Vec3 } from "./types";

/** Rodrigues rotation of v about axis (any length) by deg degrees. Right-handed: +90 about +z takes +x to +y. */
export function rotate(v: Vec3, axis: Vec3, deg: number): Vec3 {
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  const [kx, ky, kz] = [axis[0] / len, axis[1] / len, axis[2] / len];
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  const d = (kx * v[0] + ky * v[1] + kz * v[2]) * (1 - c);
  return [
    v[0] * c + (ky * v[2] - kz * v[1]) * s + kx * d,
    v[1] * c + (kz * v[0] - kx * v[2]) * s + ky * d,
    v[2] * c + (kx * v[1] - ky * v[0]) * s + kz * d,
  ];
}

/**
 * p_final = p + sum over tools of delta_t(p, value_t). Every delta starts from the BASE position, so the
 * order of the tools does not matter. A missing value is 0. Writes into `out` (reused on every slider move)
 * and returns it; `base` is never changed.
 */
export function applyTools(
  base: ArrayLike<number>, tools: Tool[], values: Record<string, number>,
  out: Float64Array = new Float64Array(base.length),
): Float64Array {
  out.set(base);
  for (const tool of tools) {
    const value = values[tool.id] ?? 0;
    if (value === 0) continue;
    tool.indices.forEach((vi, j) => {
      const w = tool.weights[j];
      const o = 3 * vi;
      if (tool.kind === "displace") {
        const vec = tool.vectors![j];
        for (let c = 0; c < 3; c++) out[o + c] += value * w * vec[c];
        return;
      }
      const pivot = tool.pivot!;
      const q: Vec3 = [base[o] - pivot[0], base[o + 1] - pivot[1], base[o + 2] - pivot[2]];
      const r = rotate(q, tool.axis!, value * w);
      for (let c = 0; c < 3; c++) out[o + c] += r[c] - q[c];
    });
  }
  return out;
}

/** Vertices at the same position (0.01 mm grid) share a group id, so normals do not crack at UV seams. */
export function weldGroups(positions: ArrayLike<number>): Uint32Array {
  const ids = new Map<string, number>();
  const group = new Uint32Array(positions.length / 3);
  for (let i = 0; i < group.length; i++) {
    const key = `${Math.round(positions[3 * i] * 100)},${Math.round(positions[3 * i + 1] * 100)},${Math.round(positions[3 * i + 2] * 100)}`;
    if (!ids.has(key)) ids.set(key, ids.size);
    group[i] = ids.get(key)!;
  }
  return group;
}

/** Area-weighted vertex normals, summed over each weld group. Faces are counter-clockwise from outside. */
export function computeNormals(
  positions: ArrayLike<number>, index: ArrayLike<number>, group: Uint32Array,
  out: Float32Array = new Float32Array(positions.length),
): Float32Array {
  let groups = 0;
  for (const g of group) groups = Math.max(groups, g + 1);
  const acc = new Float64Array(3 * groups);
  const p = positions;
  for (let f = 0; f < index.length; f += 3) {
    const a = 3 * index[f], b = 3 * index[f + 1], c = 3 * index[f + 2];
    const u0 = p[b] - p[a], u1 = p[b + 1] - p[a + 1], u2 = p[b + 2] - p[a + 2];
    const v0 = p[c] - p[a], v1 = p[c + 1] - p[a + 1], v2 = p[c + 2] - p[a + 2];
    const n0 = u1 * v2 - u2 * v1, n1 = u2 * v0 - u0 * v2, n2 = u0 * v1 - u1 * v0;
    for (const vi of [a / 3, b / 3, c / 3]) {
      const g = 3 * group[vi];
      acc[g] += n0; acc[g + 1] += n1; acc[g + 2] += n2;
    }
  }
  for (let vi = 0; vi < group.length; vi++) {
    const g = 3 * group[vi];
    const len = Math.hypot(acc[g], acc[g + 1], acc[g + 2]) || 1;
    for (let i = 0; i < 3; i++) out[3 * vi + i] = acc[g + i] / len;
  }
  return out;
}
