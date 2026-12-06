// İyileştir (DECISIONS row 30, design #332/#337, head3d.js idealValues): the tool values nearest to the current ones
// that bring the panel's measures into the chosen band (Kadın, Erkek, Genel; never inferred from the face), plus a
// straight dorsal line. A deterministic search over the tool values, not a learned model: a coordinate descent from
// the person's values and from a few fixed spread starts, then every move pulled back as far as the result allows.
// Never worse: no fewer measures in band, no measure pushed further out of its band, no bigger
// hump, no longer nose or lower tip (ONE_WAY). Pure: the unedited head in mm, tools.json, landmarks.json and the
// current values in; values and the counts out.
import { type BandSet, type LandmarksFile, MEASURES, pointsAt } from "./measure";
import { snap } from "./editor-state";
import { t } from "./strings";
import { applyTools } from "./tools";
import type { Tool } from "./types";

type Values = Record<string, number>;

/** The dorsal line's band per set, in mm above the nasion–tip line (negative: a slight scoop). Not a panel measure. */
export const DORSUM: Record<BandSet, [number, number]> = { general: [-1, 0.5], female: [-1.5, 0], male: [-0.5, 1] };

/** İyileştir's aim for the supratip, mm above the nasion–tip line: a slight break just above the tip, more marked for
 *  Kadın (MC, 6 Dec, via main #1481: "kökten uç üstüne düz sırt, uçtan hemen önce hafif kırılma, kadında daha belirgin"). */
export const SUPRATIP_BREAK: Record<BandSet, number> = { female: -1, general: -0.5, male: -0.3 };

/** A copy of the head with only the landmark vertices and the dorsum midline, so the search can run thousands of times. */
export function landmarkHead(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile) {
  // The dorsum: the midline vertices that dorsal_hump and supratip_break move most, so the supratip, just above the tip,
  // counts too (a bump there stayed after İyileştir). The midline is the nasion's x: heads are not centred on x = 0.
  const mid = file.points.nasion ? base[3 * file.points.nasion.index]! : 0, dorsum: number[] = [], supratip: number[] = [];
  for (const t of tools) if (DORSUM_TOOLS.includes(t.id))
    t.indices.forEach((g, k) => {
      if (t.weights[k]! <= 0.6 || Math.abs(base[3 * g]! - mid) >= 2) return;
      if (!dorsum.includes(g)) dorsum.push(g);
      if (t.id === "supratip_break") supratip.push(g);
    });
  const ids = [...new Set([...Object.values(file.points).map((p) => p!.index), ...dorsum])], at = new Map(ids.map((g, j) => [g, j]));
  const sub = new Float64Array(3 * ids.length);
  ids.forEach((g, j) => { sub[3 * j] = base[3 * g]!; sub[3 * j + 1] = base[3 * g + 1]!; sub[3 * j + 2] = base[3 * g + 2]!; });
  const small = tools.map((t) => {
    const keep = t.indices.flatMap((g, k) => (at.has(g) ? [k] : []));
    return { ...t, indices: keep.map((k) => at.get(t.indices[k]!)!), weights: keep.map((k) => t.weights[k]!), vectors: t.vectors && keep.map((k) => t.vectors![k]!) };
  });
  const points = Object.fromEntries(Object.entries(file.points).map(([k, p]) => [k, { ...p!, index: at.get(p!.index)! }]));
  return { base: sub, tools: small, file: { ...file, points } as LandmarksFile, dorsum: dorsum.map((g) => at.get(g)!), supratip: supratip.map((g) => at.get(g)!) };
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

/** The way İyileştir may move a tool from where the person left it: never a higher hump (design #1102), a longer
 *  nose, a lower tip, a dropped columella, or a more projected tip unless Goode is below its band (MC, 6 Dec:
 *  "burnu sivriltiyor, aşağı doğru uzatıyor"; main #1436). */
export const ONE_WAY: Record<string, "up" | "down"> = { dorsal_hump: "down", nose_length: "down", columella_show: "down", tip_rotation: "up", tip_projection: "down", supratip_break: "up" };

/** The tools that shape the dorsum, in the hump step's order; supratip_break lowers the supratip as it goes up. */
const DORSUM_TOOLS = ["dorsal_hump", "supratip_break"];

/** Panel measures İyileştir does not aim at: the chin is not the nose's to fix. It is still guarded: radix_height moves
 *  the nasion it is measured from, and İyileştir never pushes it further out of its band (main-rev1 on #479). */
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

/** One click's search from `start`; its guards (no fewer in band, the one-way limits) hold against `origin`. */
function idealOnce(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile, start: Values, band: BandSet, origin: Values = start): Ideal {
  const lh = landmarkHead(base, tools, file), out = new Float64Array(lh.base.length);
  const nasion = file.points.nasion && lh.file.points.nasion!.index, tip = file.points.pronasale && lh.file.points.pronasale!.index;
  const ears = (["tragion_left", "tragion_right"] as const).flatMap((k) => (lh.file.points[k] ? [lh.file.points[k]!.index] : []));
  type Goal = { id: string; lo: number; hi: number; a: number; b: number; s: number; unit: string; own?: boolean; guard?: boolean };
  // The chin is not the nose's: no nose tool should chase it (radix_height moves the nasion it is measured from).
  const goal: Goal[] = MEASURES.map((m) => { const [lo, hi] = m.bands[band], pad = (hi - lo) * 0.15; return { id: m.id, lo, hi, a: lo + pad, b: hi - pad, s: hi - lo, unit: m.unit, guard: OFF_GOAL.has(m.id) }; });
  const [dlo, dhi] = DORSUM[band];
  // The dorsum counts from above only: a hump is flattened, a scoop (FLAME heads sit ~1,8 mm below the line) is left.
  if (nasion !== undefined && tip !== undefined) goal.push({ id: "dorsum", lo: -Infinity, hi: dhi, a: -Infinity, b: dhi - (dhi - dlo) * 0.15, s: dhi - dlo, unit: "mm", own: true });
  const measured = (v: Values): Record<string, number | null> => {
    const pos = applyTools(lh.base, lh.tools, v, out), p = pointsAt(lh.file, pos);
    const line = nasion !== undefined && tip !== undefined;
    return { ...Object.fromEntries(MEASURES.map((m) => [m.id, m.value(p)])), dorsum: line ? dorsalRise(pos, nasion, tip, lh.dorsum, ears) : null,
      supratip: line && lh.supratip.length ? dorsalRise(pos, nasion, tip, lh.supratip, ears) : null };
  };
  const ok = (x: number | null): x is number => x !== null && Number.isFinite(x);
  const inBand = (mv: Record<string, number | null>) => goal.filter((g) => !g.own && !g.guard && ok(mv[g.id]!) && mv[g.id]! >= g.lo - 1e-6 && mv[g.id]! <= g.hi + 1e-6).length;
  // A measure out of its band costs 1, then its capped distance to the aim; a small pull keeps idle tools still. The
  // dorsum is no goal here: the hump step (`from`) lowers it with the hump tool alone, then it is only guarded, since
  // the radix or the tip shift the line it is read from (main-rev1 on #479). No measure goes further out of its band
  // at all: a 15° tip lift once opened a too open nasolabial angle further (synthetic heads, #1427).
  const outOf = (g: Goal, x: number | null) => (ok(x) ? Math.max(0, g.lo - x, x - g.hi) : 0);
  const mvStart0 = measured(Object.fromEntries(tools.map((t) => [t.id, origin[t.id] ?? 0]))), nFrom = inBand(mvStart0);
  // Measured from the person's current values (main #1445): a measure in its band stays in it, the chin included, and
  // one out of its band goes no further out. No slack: a slack is spent afresh on every click and adds up over the
  // rounds of a click (main-rev1 on #479).
  const allowed = new Map(goal.filter((g) => !g.own).map((g) => [g.id, outOf(g, mvStart0[g.id]!)]));
  // The hump step's budget for a measure out of band is anchored to the unedited head (all tools at 0), so a second
  // click finds none left (main #1483); a measure in its band stays in it.
  const mvZero = measured({});
  const humpAllowed = new Map(goal.filter((g) => !g.own).map((g) => [g.id, allowed.get(g.id)! > 0 ? Math.max(allowed.get(g.id)!, outOf(g, mvZero[g.id]!) + (HUMP_SLACK[g.unit] ?? 0)) : 0]));
  const worse = (mv: Record<string, number | null>, hump = false) => goal.reduce((s, g) => {
    if (g.own) return s;
    const more = outOf(g, mv[g.id]!) - (hump ? humpAllowed : allowed).get(g.id)!;
    return more > 1e-6 ? s + 100 + (10 * more) / g.s : s;
  }, 0);
  const cost = (v: Values) => {
    const mv = measured(v);
    // Never worse, before anything else: no measure further out, no fewer measures in band than at the start.
    let c = worse(mv) + 100 * Math.max(0, nFrom - inBand(mv));
    for (const g of goal) {
      const x = mv[g.id]!;
      if (g.guard || !ok(x)) continue;
      const d = x < g.a ? g.a - x : x > g.b ? x - g.b : 0;
      if (g.own) continue;
      c += (x < g.lo || x > g.hi ? 1 : 0) + Math.min((d / g.s) ** 2, 1);
    }
    c += 100 * Math.max(0, dorsumOff(mv) - dA - 1e-9); // no higher hump than after the hump step
    for (const t of tools) c += 0.02 * (((v[t.id] ?? 0) - (start[t.id] ?? 0)) / (t.max - t.min)) ** 2;
    return c;
  };
  // Each tool moves only the way a nose is corrected, never past where the person left it (see ONE_WAY).
  const goodeLow = ok(mvStart0.goode ?? null) && mvStart0.goode! < MEASURES.find((m) => m.id === "goode")!.bands[band][0];
  const down = (t: Tool) => ONE_WAY[t.id] === "down" && !(t.id === "tip_projection" && goodeLow); // an under-projected tip may rise
  const top = (t: Tool) => (down(t) ? Math.min(t.max, origin[t.id] ?? 0) : t.max);
  const bottom = (t: Tool) => (ONE_WAY[t.id] === "up" ? Math.max(t.min, origin[t.id] ?? 0) : t.min);
  // Clamped after rounding, so an off-grid start (−0,04) never rounds up past its own cap (#427 review).
  const snap = (t: Tool, x: number) => Math.max(bottom(t), Math.min(top(t), +(Math.round(Math.min(t.max, Math.max(t.min, x)) / t.step) * t.step).toFixed(2)));
  const start0: Values = Object.fromEntries(tools.map((t) => [t.id, start[t.id] ?? 0]));
  // Coordinate descent on `cost` from `v0`: big steps first, then finer ones.
  const descend = (v0: Values): Values => {
    const v = { ...v0 };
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
    return v;
  };
  const dorsumGoal = goal.find((g) => g.own);
  const outside = (x: number | null | undefined, lo: number, hi: number) => (ok(x ?? null) ? Math.max(0, lo - x!, x! - hi) : 0);
  // How far the dorsum rises above its aim (15 % inside the band's top) plus how far the supratip sits above its break.
  const dorsumOff = (mv: Record<string, number | null>) =>
    dorsumGoal ? outside(mv.dorsum, -Infinity, dorsumGoal.b) + outside(mv.supratip, -Infinity, SUPRATIP_BREAK[band]) : 0;
  // The hump step: only the dorsum tools (the hump, then the supratip), a grid step at a time, each step taken by the
  // tool that lowers the highest dorsum point, down to the aim, the tools' ends or the first cost to another measure.
  const from: Values = (() => {
    const v = { ...start0 }, own = DORSUM_TOOLS.flatMap((id) => tools.filter((t) => t.id === id));
    for (let off = dorsumOff(measured(v)); off > 1e-9;) {
      let took = false;
      for (const t of own) {
        const x = snap(t, v[t.id]! + (ONE_WAY[t.id] === "up" ? 1 : -1) * t.step);
        if (x === v[t.id]) continue;
        const mv = measured({ ...v, [t.id]: x }), next = dorsumOff(mv);
        if (next >= off - 1e-9 || worse(mv, true) > 0 || inBand(mv) < nFrom) continue; // must help, cost nothing seen
        v[t.id] = x; off = next; took = true;
        break;
      }
      if (!took) break;
    }
    return v;
  })();
  const dA = dorsumOff(measured(from)), mvHump = measured(from);
  // From here on nothing goes further out than after the hump step: the rest must not trade its unseen slack for more.
  for (const g of goal) if (!g.own) allowed.set(g.id, Math.max(allowed.get(g.id)!, outOf(g, mvHump[g.id]!)));
  const change = (v: Values) => tools.reduce((s, t) => s + Math.abs((v[t.id]! - from[t.id]!) / (t.max - t.min)), 0);
  // Pull each moved tool back toward the start while every guard holds and no measure it brought in leaves its aim:
  // this drops moves that only crept toward a measure out of reach (radix_height at −3 for a nasofrontal of 148°).
  const mvFrom = measured(from);
  const wasIn = (g: Goal) => ok(mvFrom[g.id]!) && mvFrom[g.id]! >= g.lo - 1e-6 && mvFrom[g.id]! <= g.hi + 1e-6;
  // `trade` also tries pairs: one tool back while another makes up for it, kept when the total change shrinks.
  const prune = (v0: Values, trade = false): Values => {
    let v = { ...v0 };
    const mv0 = measured(v);
    const held = goal.filter((g) => !g.own && !g.guard && ok(mv0[g.id]!) && !wasIn(g)), n0 = inBand(mv0), d0 = dorsumOff(mv0);
    const aimed = held.filter((g) => mv0[g.id]! >= g.a - 1e-6 && mv0[g.id]! <= g.b + 1e-6);
    const w0 = worse(mv0);
    const keeps = (w: Values) => { const mv = measured(w); return inBand(mv) >= n0 && dorsumOff(mv) <= d0 + 1e-9 && worse(mv) <= w0 + 1e-9
      && aimed.every((g) => ok(mv[g.id]!) && mv[g.id]! >= g.a - 1e-6 && mv[g.id]! <= g.b + 1e-6); };
    const back = (t: Tool, w: Values, steps: number) => { // `steps` grid steps toward the start, never past it
      const dir = Math.sign(from[t.id]! - w[t.id]!), x = snap(t, w[t.id]! + dir * steps * t.step);
      return Math.sign(from[t.id]! - x) === -dir ? from[t.id]! : x;
    };
    const moved = () => tools.filter((t) => v[t.id] !== from[t.id])
      .sort((p, q) => Math.abs((v[q.id]! - from[q.id]!) / (q.max - q.min)) - Math.abs((v[p.id]! - from[p.id]!) / (p.max - p.min)));
    const single = () => {
      for (const t of moved()) {
        if (keeps({ ...v, [t.id]: from[t.id]! })) { v = { ...v, [t.id]: from[t.id]! }; continue; } // not needed at all
        for (;;) {
          const x = back(t, v, 1);
          if (x === v[t.id] || !keeps({ ...v, [t.id]: x })) break;
          v = { ...v, [t.id]: x };
        }
      }
    };
    single();
    if (!trade) return v;
    for (let round = 0, better = true; better && round < 20; round++) {
      better = false;
      search: for (const t of moved()) {
        for (const chunk of [8, 4, 2, 1]) {
          const x = back(t, v, chunk);
          if (x === v[t.id]) continue;
          const w = { ...v, [t.id]: x };
          if (keeps(w)) { v = w; better = true; break search; }
          for (const u of tools) {
            if (u === t) continue;
            for (const m of [1, 2, 4, 8, 16]) for (const dir of [1, -1]) {
              const y = snap(u, w[u.id]! + dir * m * u.step);
              if (y === w[u.id]) continue;
              const w2 = { ...w, [u.id]: y };
              if (change(w2) < change(v) - 1e-9 && keeps(w2)) { v = w2; better = true; break search; }
            }
          }
        }
      }
    }
    single();
    return v;
  };
  // Fixed starts (the person's values, then a fixed spread) so the descent is not stuck in the first dip. The best
  // wins: nothing worse, no fewer in band, no higher hump, then the most in band, then the smallest change.
  const starts: Values[] = [from];
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
  for (let k = 0; k < SPREAD_STARTS; k++) starts.push(Object.fromEntries(tools.map((t) => [t.id, snap(t, from[t.id]! + rnd() * (t.max - t.min) * 0.3)])));
  const score = (v: Values) => { const mv = measured(v), n = inBand(mv); return [-worse(mv), Math.min(0, n - nFrom), -Math.max(0, dorsumOff(mv) - dA), n, -change(v)] as const; };
  const better = (p: readonly number[], q: readonly number[]) =>
    Math.abs(p[0]! - q[0]!) > 1e-9 ? p[0]! > q[0]! : p[1]! !== q[1]! ? p[1]! > q[1]! : Math.abs(p[2]! - q[2]!) > 1e-9 ? p[2]! > q[2]! : p[3]! !== q[3]! ? p[3]! > q[3]! : p[4]! > q[4]! + 1e-9;
  let v = from, s = score(from); // `from` holds the hump step already
  for (const s0 of starts) {
    const cand = prune(descend(s0)), sc = score(cand);
    if (better(sc, s)) { v = cand; s = sc; }
  }
  if (v !== from) v = prune(v, true); // the winner only: pairs cost more searches
  const mvStart = measured(start0), total = goal.filter((g) => !g.own && !g.guard && ok(mvStart[g.id]!)).length;
  return { values: v, before: inBand(mvStart), after: inBand(measured(v)), total, changed: tools.some((t) => v[t.id] !== start0[t.id]) };
}

/** The values nearest to `start` that bring the measures into `band`; see the file head. A second click from the
 *  result changes nothing: the search runs again from its own result until it holds (at most 4 rounds). */
export function idealValues(base: ArrayLike<number>, tools: Tool[], file: LandmarksFile, start: Values, band: BandSet): Ideal {
  const first = idealOnce(base, tools, file, start, band);
  let v = first.values, after = first.after;
  for (let round = 1; round < 4 && first.changed; round++) {
    const again = idealOnce(base, tools, file, v, band, start); // guards from the click's start: nothing adds up
    if (!again.changed) break;
    v = again.values; after = again.after;
  }
  return { values: v, before: first.before, after, total: first.total, changed: tools.some((t) => v[t.id] !== (start[t.id] ?? 0)) };
}


/** The hump step's only slack, for a measure already out of its band, counted from the unedited head: the dorsum tools
 *  nudge the tip a little, which moved a nasofrontal of 148° by 0,01° and kept a 0,8 mm supratip bump. Too small to see. */
const HUMP_SLACK: Record<string, number> = { deg: 0.5, mm: 0.2, ratio: 0.005 };

/** Spread starts beside the person's own values (see idealValues). */
const SPREAD_STARTS = 6;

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
