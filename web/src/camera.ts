// Camera moves between the standard views (F7). Pure math on plain arrays, in any unit.
// The camera swings around the target at a changing distance, so it never cuts through the head.
import type { Vec3 } from "./types";

export interface Pose { position: Vec3; target: Vec3; up: Vec3 }

/** Slow start, slow end: 0 -> 0, 0.5 -> 0.5, 1 -> 1. */
export const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: Vec3, b: Vec3, s = 1): Vec3 => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const len = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: Vec3) => scale(a, 1 / (len(a) || 1));
const lerp = (a: Vec3, b: Vec3, t: number) => add(a, add(b, a, -1), t);

/** Turns unit vector a toward unit vector b; t = 0 is a, 1 is b. */
function slerp(a: Vec3, b: Vec3, t: number): Vec3 {
  const angle = Math.acos(Math.min(1, Math.max(-1, dot(a, b))));
  if (angle < 1e-6) return a;
  if (Math.PI - angle < 1e-3) {
    // Opposite sides (left profile to right profile): no single shortest way, so pass in front of the face (+Z).
    let mid = add([0, 0, 1], a, -dot([0, 0, 1], a));
    if (len(mid) < 1e-6) mid = add([0, 1, 0], a, -dot([0, 1, 0], a)); // a looks along Z: pass above
    mid = unit(mid);
    return t < 0.5 ? slerp(a, mid, 2 * t) : slerp(mid, b, 2 * t - 1);
  }
  const s = Math.sin(angle);
  return add(scale(a, Math.sin((1 - t) * angle) / s), b, Math.sin(t * angle) / s);
}

/** The camera at fraction t (already eased) of the way from pose a to pose b. */
export function poseAt(a: Pose, b: Pose, t: number): Pose {
  if (t <= 0) return a;
  if (t >= 1) return b;
  const target = lerp(a.target, b.target, t);
  const oa = add(a.position, a.target, -1);
  const ob = add(b.position, b.target, -1);
  const dir = slerp(unit(oa), unit(ob), t);
  const dist = len(oa) + (len(ob) - len(oa)) * t;
  return { position: add(target, dir, dist), target, up: unit(lerp(a.up, b.up, t)) };
}
