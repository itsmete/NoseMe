// İyileştir (DECISIONS row 30, design #332/#337, head3d.js idealValues): the tool values nearest to the current ones
// that bring the panel's measures into the chosen band (Kadın, Erkek, Genel; never inferred from the face), plus a
// straight dorsal line. A deterministic coordinate descent over the tool values, not a learned model. Pure: the
// unedited head in mm, tools.json, landmarks.json and the current values in; values and the counts out.
import { type BandSet, type LandmarksFile, MEASURES, pointsAt } from "./measure";
import { snap } from "./editor-state";
import { t } from "./strings";
import { applyTools } from "./tools";
import type { Tool } from "./types";

type Values = Record<string, number>;

/** The dorsal line's band per set, in mm above the nasion–tip line (negative: a slight scoop). Not a panel measure. */
export const DORSUM: Record<BandSet, [number, number]> = { general: [-1, 0.5], female: [-1.5, 0], male: [-0.5, 1] };

/** A copy of the head with only the landmark vertices and the dorsum midline, so the search can run thousands of times. */
export function landmarkHead(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile) {
  const hump = tools.find((t) => t.id === "dorsal_hump"), dorsum: number[] = [];
  if (hump) hump.indices.forEach((g, k) => { if (hump.weights[k]! > 0.6 && Math.abs(base[3 * g]!) < 2) dorsum.push(g); });
  const ids = [...new Set([...Object.values(file.points).map((p) => p!.index), ...dorsum])], at = new Map(ids.map((g, j) => [g, j]));
  const sub = new Float64Array(3 * ids.length);
  ids.forEach((g, j) => { sub[3 * j] = base[3 * g]!; sub[3 * j + 1] = base[3 * g + 1]!; sub[3 * j + 2] = base[3 * g + 2]!; });
  const small = tools.map((t) => {
    const keep = t.indices.flatMap((g, k) => (at.has(g) ? [k] : []));
    return { ...t, indices: keep.map((k) => at.get(t.indices[k]!)!), weights: keep.map((k) => t.weights[k]!), vectors: t.vectors && keep.map((k) => t.vectors![k]!) };
  });
  const points = Object.fromEntries(Object.entries(file.points).map(([k, p]) => [k, { ...p!, index: at.get(p!.index)! }]));
  return { base: sub, tools: small, file: { ...file, points } as LandmarksFile, dorsum: dorsum.map((g) => at.get(g)!) };
}

/** How far the dorsum rises above the nasion–tip line in the profile (YZ), in mm; 0 without a dorsum. "Front" is
 *  away from `back` (the ears, tragion) when given, so a head facing −z measures the same; else +z is the front. */
export function dorsalRise(pos: ArrayLike<number>, nasion: number, tip: number, dorsum: number[], back: number[] = []): number {
  if (!dorsum.length) return 0;
  const at = (i: number) => [pos[3 * i + 2]!, pos[3 * i + 1]!] as const; // (z, y)
  const N = at(nasion), T = at(tip), dz = T[0] - N[0], dy = T[1] - N[1], len = Math.hypot(dz, dy) || 1;
  let oz = -dy / len, oy = dz / len;
  const B = back.length ? back.map(at).reduce((s, p) => [s[0] + p[0] / back.length, s[1] + p[1] / back.length], [0, 0]) : null;
  const behind = B ? (B[0] - N[0]) * oz + (B[1] - N[1]) * oy > 0 : oz < 0; // the ears lie behind the line
  if (behind) { oz = -oz; oy = -oy; } // toward the front
  return Math.max(...dorsum.map((i) => { const p = at(i); return (p[0] - N[0]) * oz + (p[1] - N[1]) * oy; }));
}

/**
 * The way İyileştir may move a tool from where the person left it. It never raises a hump (MC, 6 Dec; design #1102),
 * and never lengthens the nose, turns the tip down or drops the columella (MC, 6 Dec: "burnu sivriltiyor, aşağı doğru
 * uzatıyor"): chasing the nasolabial and Goode bands that way gave a long, pointed, drooping tip.
 */
export const ONE_WAY: Record<string, "up" | "down"> = { dorsal_hump: "down", nose_length: "down", columella_show: "down", tip_rotation: "up" };

/** Panel measures İyileştir does not aim at: the chin is not the nose's to fix. */
const OFF_GOAL = new Set(["chin"]);

export interface Ideal { values: Values; before: number; after: number; total: number; changed: boolean }

/** The values nearest to `start` with every measure inside its band, aiming 15 % inside the edges; see the file head. */
/** Every measure's value (and the dorsal rise) for a set of tool values, on the head once reduced to its landmark
 *  vertices, so a slider's ideal band can resample it quickly (design #394). */
export function measurer(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile): (values: Values) => Record<string, number | null> {
  const lh = landmarkHead(base, tools, file), out = new Float64Array(lh.base.length);
  const nasion = file.points.nasion && lh.file.points.nasion!.index, tip = file.points.pronasale && lh.file.points.pronasale!.index;
  const ears = (["tragion_left", "tragion_right"] as const).flatMap((k) => (lh.file.points[k] ? [lh.file.points[k]!.index] : []));
  return (values) => {
    const pos = applyTools(lh.base, lh.tools, values, out), p = pointsAt(lh.file, pos);
    return { ...Object.fromEntries(MEASURES.map((m) => [m.id, m.value(p)])),
      dorsum: nasion !== undefined && tip !== undefined ? dorsalRise(pos, nasion, tip, lh.dorsum, ears) : null };
  };
}

export function idealValues(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile, start: Values, band: BandSet): Ideal {
  const lh = landmarkHead(base, tools, file), out = new Float64Array(lh.base.length);
  const nasion = file.points.nasion && lh.file.points.nasion!.index, tip = file.points.pronasale && lh.file.points.pronasale!.index;
  const ears = (["tragion_left", "tragion_right"] as const).flatMap((k) => (lh.file.points[k] ? [lh.file.points[k]!.index] : []));
  type Goal = { id: string; lo: number; hi: number; a: number; b: number; s: number; own?: boolean };
  // The chin is not the nose's: no nose tool should chase it (radix_height moves the nasion it is measured from).
  const goal: Goal[] = MEASURES.filter((m) => !OFF_GOAL.has(m.id)).map((m) => { const [lo, hi] = m.bands[band], pad = (hi - lo) * 0.15; return { id: m.id, lo, hi, a: lo + pad, b: hi - pad, s: hi - lo }; });
  const [dlo, dhi] = DORSUM[band];
  if (nasion !== undefined && tip !== undefined) goal.push({ id: "dorsum", lo: dlo, hi: dhi, a: dlo + (dhi - dlo) * 0.15, b: dhi - (dhi - dlo) * 0.15, s: dhi - dlo, own: true });
  const measured = (v: Values): Record<string, number | null> => {
    const pos = applyTools(lh.base, lh.tools, v, out), p = pointsAt(lh.file, pos);
    return { ...Object.fromEntries(MEASURES.map((m) => [m.id, m.value(p)])), dorsum: nasion !== undefined && tip !== undefined ? dorsalRise(pos, nasion, tip, lh.dorsum, ears) : null };
  };
  const ok = (x: number | null): x is number => x !== null && Number.isFinite(x);
  const inBand = (mv: Record<string, number | null>) => goal.filter((g) => !g.own && ok(mv[g.id]!) && mv[g.id]! >= g.lo - 1e-6 && mv[g.id]! <= g.hi + 1e-6).length;
  // A measure out of its band costs 1, so the count comes first; then the distance to the goal, capped, so a measure
  // no nose tool can reach (the chin) does not pull the others along. A small pull keeps idle tools where they are.
  // The dorsum outranks every measure together (MC, 6 Dec: İyileştir flattens the dorsum; it never trades a bigger
  // hump for other counts).
  const cost = (v: Values) => {
    const mv = measured(v);
    let c = 0;
    for (const g of goal) {
      const x = mv[g.id]!;
      if (!ok(x)) continue;
      const d = x < g.a ? g.a - x : x > g.b ? x - g.b : 0;
      c += ((x < g.lo || x > g.hi ? 1 : 0) + Math.min((d / g.s) ** 2, 1)) * (g.own ? goal.length + 1 : 1);
    }
    for (const t of tools) c += 0.02 * (((v[t.id] ?? 0) - (start[t.id] ?? 0)) / (t.max - t.min)) ** 2;
    return c;
  };
  // Each tool moves only the way a nose is corrected, never past where the person left it (see ONE_WAY).
  const top = (t: Tool) => (ONE_WAY[t.id] === "down" ? Math.min(t.max, start[t.id] ?? 0) : t.max);
  const bottom = (t: Tool) => (ONE_WAY[t.id] === "up" ? Math.max(t.min, start[t.id] ?? 0) : t.min);
  // Clamped after rounding, so an off-grid start (−0,04) never rounds up past its own cap (#427 review).
  const snap = (t: Tool, x: number) => Math.max(bottom(t), Math.min(top(t), +(Math.round(Math.min(t.max, Math.max(t.min, x)) / t.step) * t.step).toFixed(2)));
  const v: Values = Object.fromEntries(tools.map((t) => [t.id, start[t.id] ?? 0]));
  let best = cost(v);
  for (let frac = 1 / 4; frac >= 1 / 128; frac /= 2) {
    for (let pass = 0, moved = true; moved && pass < 24; pass++) {
      moved = false;
      for (const t of tools) {
        const step = Math.max(t.step, (t.max - t.min) * frac);
        for (const dir of [1, -1]) {
          const old = v[t.id]!, x = snap(t, old + dir * step);
          if (x === old) continue;
          v[t.id] = x;
          const c = cost(v);
          if (c < best - 1e-9) { best = c; moved = true; } else v[t.id] = old;
        }
      }
    }
  }
  const total = goal.filter((g) => !g.own && ok(measured(start)[g.id]!)).length;
  return { values: v, before: inBand(measured(start)), after: inBand(measured(v)), total, changed: tools.some((t) => v[t.id] !== (start[t.id] ?? 0)) };
}

/** The glide's values at eased time `e` (0 to 1) from `from` to `to`. */
export const glideAt = (from: Values, to: Values, e: number): Values =>
  Object.fromEntries(Object.keys(to).map((k) => [k, e >= 1 ? to[k]! : (from[k] ?? 0) + (to[k]! - (from[k] ?? 0)) * e]));

/** The glide's ease-out (cubic) over `total` ms (650 for İyileştir, 380 for a preset), from the time since it
 *  started; at once under reduced motion. */
export const glideEase = (ms: number, reduced: boolean, total = 650) => (reduced ? 1 : 1 - Math.pow(1 - Math.min(1, ms / total), 3));


/** The menu's keys: up and down wrap, Home and End jump; the index to focus, or null for any other key. */
export function menuKey(key: string, i: number, n: number): number | null {
  const to: Record<string, number> = { ArrowDown: (i + 1) % n, ArrowUp: (i - 1 + n) % n, Home: 0, End: n - 1 };
  return key in to ? to[key]! : null;
}

/** Every value on its tool's grid: a glide stopped by hand keeps the nearest step, never a value between steps. */
export const snapValues = (tools: Tool[], v: Values): Values => Object.fromEntries(tools.map((tool) => [tool.id, snap(tool, v[tool.id] ?? 0)]));
