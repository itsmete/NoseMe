// Automatic shutter (#139, DECISIONS row 23): the camera shoots by itself only when the photo is good, and the shot
// then waits in review for "Kullan". Pure timing on plain readings; the camera screens feed one reading per preview
// frame and act on the answer. A face that cannot be read never shoots by itself: there the shutter button does.
import type { Analysis } from "./analysis/analyze";

/** How long every check must keep passing, without a break, before the shot. */
export const HOLD_MS = 1500;
/** Over the hold the head may turn this much at most (max minus min measured yaw), or the hold starts over. */
export const STEADY_DEG = 3;
/** After a shot or a new aim no hold starts for this long, so one pose is never taken twice. */
export const LOCK_MS = 1500;

/** One preview frame: every check passes, and the measured yaw (null without a face). */
export interface Reading { ok: boolean; yaw: number | null }
export interface AutoState { holdSince: number | null; yawMin: number; yawMax: number; lockUntil: number }
export type Act = { kind: "wait" } | { kind: "hold"; since: number } | { kind: "shoot" };

/** The ring that fills while a pose is held (HOLD_MS); the shot follows by itself. Styled by `.hold` in style.css. */
export const HOLD_RING = `<svg class="hold" viewBox="0 0 100 100" aria-hidden="true" style="--hold:${HOLD_MS}ms"><circle cx="50" cy="50" r="47" pathLength="100"/></svg>`;

export const IDLE: AutoState = { holdSince: null, yawMin: 0, yawMax: 0, lockUntil: 0 };

/** The state for a new aim (a retake, the next view): idle, and locked for LOCK_MS from `now`. */
export const rearm = (now: number): AutoState => ({ ...IDLE, lockUntil: now + LOCK_MS });

/** The reading of one analysed frame; `ok` comes from the screen's own checks. */
export function reading(a: Analysis | null, ok: boolean): Reading {
  return a && "slot" in a ? { ok, yaw: a.angles.yaw } : { ok: false, yaw: null };
}

/** The next state and what to do at time `now` (ms): shoot once the checks pass for HOLD_MS with a steady head. */
export function autoStep(s: AutoState, r: Reading, now: number): { state: AutoState; act: Act } {
  if (now < s.lockUntil || !r.ok || r.yaw === null) return { state: { ...s, holdSince: null }, act: { kind: "wait" } };
  const yawMin = s.holdSince === null ? r.yaw : Math.min(s.yawMin, r.yaw);
  const yawMax = s.holdSince === null ? r.yaw : Math.max(s.yawMax, r.yaw);
  // The head moved during the hold: start over from this frame.
  if (yawMax - yawMin > STEADY_DEG) return { state: { ...s, holdSince: now, yawMin: r.yaw, yawMax: r.yaw }, act: { kind: "hold", since: now } };
  const holdSince = s.holdSince ?? now;
  if (now - holdSince >= HOLD_MS) return { state: rearm(now), act: { kind: "shoot" } };
  return { state: { ...s, holdSince, yawMin, yawMax }, act: { kind: "hold", since: holdSince } };
}
