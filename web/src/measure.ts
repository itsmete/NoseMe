// Measurements (F15, #110): web/design/compare-measures.md. Formulas from docs/ML_INTERFACE.md section 6 (the
// contract wins), measures and bands from docs/AESTHETICS.md section 3. Pure: points in mm, head frame
// (+Y up, face toward +Z), so angles "in the YZ plane" use y and z only. A missing point gives null, never 0.
import type { Vec3 } from "./types";

export const LANDMARKS = [
  "glabella", "nasion", "rhinion", "supratip", "pronasale", "columella", "subnasale", "alar_left", "alar_right",
  "alar_crease_left", "alar_crease_right", "labrale_superius", "pogonion", "endocanthion_left", "endocanthion_right",
  "tragion_left", "tragion_right",
] as const;
export type Landmark = (typeof LANDMARKS)[number];
export type Points = Partial<Record<Landmark, Vec3>>;
export interface LandmarksFile { version: "1.0"; units: "mm"; points: Partial<Record<Landmark, { index: number; position: Vec3 }>> }

/** Each landmark at its vertex in `mm` (the moved head), read by index. A point whose index is off the mesh is left out. */
export function pointsAt(file: LandmarksFile, mm: ArrayLike<number>): Points {
  const out: Points = {};
  for (const [name, p] of Object.entries(file.points) as [Landmark, { index: number }][]) {
    const o = 3 * p.index;
    if (Number.isInteger(p.index) && p.index >= 0 && o + 2 < mm.length) out[name] = [mm[o], mm[o + 1], mm[o + 2]];
  }
  return out;
}

const DEG = 180 / Math.PI;
const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

/** The angle at `v` between the rays to `a` and `b`, in the YZ plane, in degrees (0 to 180). */
export function angleYZ(v: Vec3, a: Vec3, b: Vec3): number {
  const ay = a[1] - v[1], az = a[2] - v[2], by = b[1] - v[1], bz = b[2] - v[2];
  return Math.abs(Math.atan2(ay * bz - az * by, ay * by + az * bz)) * DEG;
}

/** The acute angle between line p1-p2 and line q1-q2, in the YZ plane, in degrees (0 to 90). */
export function lineAngleYZ(p1: Vec3, p2: Vec3, q1: Vec3, q2: Vec3): number {
  const a = angleYZ([0, 0, 0], [0, p2[1] - p1[1], p2[2] - p1[2]], [0, q2[1] - q1[1], q2[2] - q1[2]]);
  return a > 90 ? 180 - a : a;
}

/** Distance of `p` from the line a-b in the YZ plane: + in front of it (toward +Z), - behind it. */
export function signedToLineYZ(p: Vec3, a: Vec3, b: Vec3): number {
  const dy = b[1] - a[1], dz = b[2] - a[2];
  const len = Math.hypot(dy, dz) || 1;
  let ny = -dz / len, nz = dy / len; // a normal of the line
  if (nz < 0 || (nz === 0 && ny < 0)) { ny = -ny; nz = -nz; } // the one that points to the front
  return (p[1] - a[1]) * ny + (p[2] - a[2]) * nz;
}

export type MeasureId = "nasofrontal" | "nasolabial" | "nasofacial" | "nasomental" | "goode" | "eline" | "chin" | "alarIntercanthal";
export type RawId = "tipProjection" | "noseLength" | "alarBase";
export type Unit = "deg" | "mm" | "ratio";
export type Note = "overRotated" | "overProjected" | "lowRadix";

const need = <T>(f: (p: Required<Points>) => T, ...names: Landmark[]) => (p: Points): T | null =>
  names.every((n) => p[n]) ? f(p as Required<Points>) : null;

const tipProjection = need((p) => p.pronasale[2] - mid(p.alar_crease_left, p.alar_crease_right)[2], "pronasale", "alar_crease_left", "alar_crease_right");
const noseLength = need((p) => dist(p.nasion, p.pronasale), "nasion", "pronasale");

export const RAW: { id: RawId; unit: Unit; view: "right90" | "front"; value: (p: Points) => number | null }[] = [
  { id: "tipProjection", unit: "mm", view: "right90", value: tipProjection },
  { id: "noseLength", unit: "mm", view: "right90", value: noseLength },
  { id: "alarBase", unit: "mm", view: "front", value: need((p) => dist(p.alar_crease_left, p.alar_crease_right), "alar_crease_left", "alar_crease_right") },
];

export type BandSet = "general" | "female" | "male";
type Range = [number, number];
export interface Measure {
  id: MeasureId;
  unit: Unit;
  view: "right90" | "front";
  bands: Record<BandSet, Range>;
  /** Past this the row gets a calm note: above (`>`) or below (`<`) the value. */
  wide?: { side: ">" | "<"; at: number; note: Note };
  value(p: Points): number | null;
}

const same = (r: Range): Record<BandSet, Range> => ({ general: r, female: r, male: r });

export const MEASURES: Measure[] = [
  { id: "nasofrontal", unit: "deg", view: "right90", bands: same([115, 130]), wide: { side: "<", at: 105, note: "lowRadix" },
    value: need((p) => angleYZ(p.nasion, p.glabella, p.pronasale), "nasion", "glabella", "pronasale") },
  { id: "nasolabial", unit: "deg", view: "right90", bands: { general: [90, 105], female: [100, 105], male: [90, 95] },
    wide: { side: ">", at: 120, note: "overRotated" },
    value: need((p) => angleYZ(p.subnasale, p.columella, p.labrale_superius), "subnasale", "columella", "labrale_superius") },
  { id: "nasofacial", unit: "deg", view: "right90", bands: same([30, 40]),
    value: need((p) => lineAngleYZ(p.glabella, p.pogonion, p.nasion, p.pronasale), "glabella", "pogonion", "nasion", "pronasale") },
  { id: "nasomental", unit: "deg", view: "right90", bands: same([120, 132]),
    value: need((p) => angleYZ(p.pronasale, p.nasion, p.pogonion), "pronasale", "nasion", "pogonion") },
  { id: "goode", unit: "ratio", view: "right90", bands: same([0.55, 0.6]), wide: { side: ">", at: 0.67, note: "overProjected" },
    value: (p) => { const t = tipProjection(p), l = noseLength(p); return t === null || l === null || l === 0 ? null : t / l; } },
  { id: "eline", unit: "mm", view: "right90", bands: same([-6, -2]),
    value: need((p) => signedToLineYZ(p.labrale_superius, p.pronasale, p.pogonion), "labrale_superius", "pronasale", "pogonion") },
  { id: "chin", unit: "mm", view: "right90", bands: { general: [-4, 2], female: [-4, 0], male: [-2, 2] },
    value: need((p) => p.pogonion[2] - p.nasion[2], "pogonion", "nasion") },
  { id: "alarIntercanthal", unit: "ratio", view: "front", bands: same([0.9, 1.1]),
    value: need((p) => {
      const e = dist(p.endocanthion_left, p.endocanthion_right);
      return e === 0 ? NaN : dist(p.alar_left, p.alar_right) / e;
    }, "alar_left", "alar_right", "endocanthion_left", "endocanthion_right") },
];

export interface Row {
  id: MeasureId;
  before: number;
  after: number;
  range: Range;
  inBand: boolean; // the after-value
  note: Note | null;
}

const finite = (v: number | null): v is number => v !== null && Number.isFinite(v);
export const within = (v: number, [lo, hi]: Range) => v >= lo - 1e-9 && v <= hi + 1e-9;

/** One row per measure that both heads can compute; a measure with a missing point is left out. */
export function analyse(before: Points, after: Points, set: BandSet): Row[] {
  return MEASURES.flatMap((m) => {
    const b = m.value(before), a = m.value(after);
    if (!finite(b) || !finite(a)) return [];
    const range = m.bands[set];
    const w = m.wide;
    const note = w && (w.side === ">" ? a > w.at : a < w.at) ? w.note : null;
    return [{ id: m.id, before: b, after: a, range, inBand: within(a, range), note }];
  });
}

/** "n of total in band", after and before, for the summary. No single score (design: no harmony number). */
export function summary(rows: Row[]) {
  return { total: rows.length, after: rows.filter((r) => r.inBand).length, before: rows.filter((r) => within(r.before, r.range)).length };
}
