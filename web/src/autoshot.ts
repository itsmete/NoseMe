// Hands-free shutter (#139): a person turned to a side cannot see the screen, so every view shoots by itself.
// Pure timing on plain readings; the camera screens feed one reading per preview frame and act on the answer.
import type { Analysis } from "./analysis/analyze";
import type { PhotoSlot } from "./analysis/pose";

/** How long every check must keep passing before the shot. */
export const HOLD_MS = 800;
/** After a shot no new hold starts for this long, so one pose is never taken twice. */
export const LOCK_MS = 1500;
/** The profile fallback's 3-2-1. */
export const COUNT_MS = 3000;
/** A face lost this soon after it was seen turning to the slot's side counts as a profile MediaPipe cannot read. */
export const SIDE_MEMORY_MS = 4000;

/** One preview frame: all checks pass; no face found; the face is seen turned to the slot's side. */
export interface Reading { ok: boolean; lost: boolean; side: boolean }
export interface AutoState { holdSince: number | null; countSince: number | null; sideAt: number | null; lockUntil: number }
export type Act = { kind: "wait" } | { kind: "hold"; since: number } | { kind: "count"; left: number } | { kind: "shoot" };

/** The ring that fills while a pose is held (HOLD_MS); the shot follows by itself. Styled by `.hold` in style.css. */
export const HOLD_RING = `<svg class="hold" viewBox="0 0 100 100" aria-hidden="true" style="--hold:${HOLD_MS}ms"><circle cx="50" cy="50" r="47" pathLength="100"/></svg>`;

export const IDLE: AutoState = { holdSince: null, countSince: null, sideAt: null, lockUntil: 0 };

/** The reading of one analysed frame; `ok` comes from the screen's own checks. */
export function reading(a: Analysis | null, slot: PhotoSlot, ok: boolean): Reading {
  if (!a || !("slot" in a)) return { ok: false, lost: true, side: false };
  const want = slot.startsWith("right") ? -1 : slot.startsWith("left") ? 1 : 0;
  return { ok, lost: false, side: want !== 0 && Math.sign(a.angles.yaw) === want && Math.abs(a.angles.yaw) >= 25 };
}

/**
 * The next state and what to do at time `now` (ms). A steady pose shoots after HOLD_MS. With `profile` (the 90°
 * slots), a face lost right after it was seen turning to that side starts a 3-2-1 that shoots unless it comes back.
 */
export function autoStep(s: AutoState, r: Reading, now: number, profile: boolean): { state: AutoState; act: Act } {
  const sideAt = r.side ? now : s.sideAt;
  if (now < s.lockUntil) return { state: { ...s, holdSince: null, countSince: null, sideAt }, act: { kind: "wait" } };
  const shot = { state: { holdSince: null, countSince: null, sideAt: null, lockUntil: now + LOCK_MS }, act: { kind: "shoot" } as Act };
  if (r.ok) {
    const holdSince = s.holdSince ?? now;
    if (now - holdSince >= HOLD_MS) return shot;
    return { state: { ...s, holdSince, countSince: null, sideAt }, act: { kind: "hold", since: holdSince } };
  }
  const profileLost = profile && r.lost && (s.countSince !== null || (sideAt !== null && now - sideAt <= SIDE_MEMORY_MS));
  if (!profileLost) return { state: { ...s, holdSince: null, countSince: null, sideAt }, act: { kind: "wait" } };
  const countSince = s.countSince ?? now;
  if (now - countSince >= COUNT_MS) return shot;
  return { state: { ...s, holdSince: null, countSince, sideAt }, act: { kind: "count", left: Math.ceil((COUNT_MS - (now - countSince)) / 1000) } };
}
