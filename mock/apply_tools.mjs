// Reference implementation of docs/ML_INTERFACE.md section 4 (applying tools).
// Positions are flat arrays [x0, y0, z0, x1, ...] in millimeters, angles in degrees.
// No dependencies, so it runs in the browser and under `node --test`.

/** Rodrigues rotation of vector v about the (not necessarily unit) axis by deg degrees. */
export function rotate(v, axis, deg) {
  const len = Math.hypot(...axis);
  const k = axis.map((a) => a / len);
  const t = (deg * Math.PI) / 180;
  const c = Math.cos(t);
  const s = Math.sin(t);
  const kxv = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
  const kdv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  return v.map((x, i) => x * c + kxv[i] * s + k[i] * kdv * (1 - c));
}

/**
 * p_final = p + sum over tools of delta_t(p, value_t). Every delta uses the BASE position p,
 * so the order of the tools does not matter. `values` maps tool id to slider value
 * (missing means 0). Returns a new Float64Array; `base` is not changed.
 */
export function applyTools(base, tools, values) {
  const out = Float64Array.from(base);
  for (const tool of tools) {
    const value = values[tool.id] ?? 0;
    if (value === 0) continue;
    tool.indices.forEach((vi, j) => {
      const w = tool.weights[j];
      const p = [base[3 * vi], base[3 * vi + 1], base[3 * vi + 2]];
      let delta;
      if (tool.kind === 'displace') {
        delta = tool.vectors[j].map((c) => value * w * c);
      } else {
        const q = p.map((c, i) => c - tool.pivot[i]);
        const r = rotate(q, tool.axis, value * w);
        delta = r.map((c, i) => c + tool.pivot[i] - p[i]);
      }
      for (let c = 0; c < 3; c++) out[3 * vi + c] += delta[c];
    });
  }
  return out;
}

/** Vertices at the same position share a group id (UV seams), so normals do not crack there. */
export function weldGroups(positions) {
  const ids = new Map();
  const group = new Uint32Array(positions.length / 3);
  for (let i = 0; i < group.length; i++) {
    const key = [0, 1, 2].map((c) => Math.round(positions[3 * i + c] * 100)).join(',');
    if (!ids.has(key)) ids.set(key, ids.size);
    group[i] = ids.get(key);
  }
  return group;
}

/** Area-weighted vertex normals, summed over each weld group. Returns a Float32Array. */
export function computeNormals(positions, index, group) {
  let groups = 0;
  for (const g of group) groups = Math.max(groups, g + 1);
  const acc = new Float64Array(3 * groups);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [index[f], index[f + 1], index[f + 2]];
    const u = [0, 1, 2].map((i) => positions[3 * b + i] - positions[3 * a + i]);
    const v = [0, 1, 2].map((i) => positions[3 * c + i] - positions[3 * a + i]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const vi of [a, b, c]) for (let i = 0; i < 3; i++) acc[3 * group[vi] + i] += n[i];
  }
  const out = new Float32Array(positions.length);
  for (let vi = 0; vi < group.length; vi++) {
    const g = 3 * group[vi];
    const len = Math.hypot(acc[g], acc[g + 1], acc[g + 2]) || 1;
    for (let i = 0; i < 3; i++) out[3 * vi + i] = acc[g + i] / len;
  }
  return out;
}
