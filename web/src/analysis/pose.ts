// Head angles and the slot a photo belongs to. Mirrors ml/src/noseme_ml/landmarks/pose.py:
// negative yaw = the person's right side faces the camera (right45 is about -45, left45 about +45).
import type { Slot } from "../types";

export type PhotoSlot = Exclude<Slot, "video">;
export interface HeadAngles { yaw: number; pitch: number; roll: number }

/** Each slot's yaw as MediaPipe reads it (about 39 for a real 45°, 70 for a full profile): what to aim at and match. */
export const MEASURED_YAW: Record<PhotoSlot, number> = { front: 0, right45: -39, left45: 39, right90: -70, left90: 70 };

/** A reading as the real turn it stands for, in whole degrees without sign: 39 for a 45° slot says 45, so the number on
 * screen agrees with the slot's target and the tick. The front keeps the reading. */
export function shownDegrees(yaw: number, slot: PhotoSlot): number {
  const real = { front: 0, right45: 45, left45: 45, right90: 90, left90: 90 }[slot];
  return Math.round(Math.abs(yaw) * (real ? real / Math.abs(MEASURED_YAW[slot]) : 1));
}

/** Turned clearly (over 10) to the side opposite the slot's; never for the front. */
export const otherSide = (yaw: number, slot: PhotoSlot) => yaw * MEASURED_YAW[slot] < 0 && Math.abs(yaw) > 10;

const deg = (rad: number) => (rad * 180) / Math.PI + 0; // + 0 turns -0 into 0

/** Angles from MediaPipe's 4x4 facial transform (16 numbers, column or row major, any uniform scale). */
export function headAngles(m: ArrayLike<number>): HeadAngles {
  // The bottom row is 0 0 0 1: in column-major data it sits at 3, 7, 11 (translation is at 12 to 14).
  const columnMajor = Math.abs(m[3]!) + Math.abs(m[7]!) + Math.abs(m[11]!) < 1e-6;
  const r = (row: number, col: number) => m[columnMajor ? col * 4 + row : row * 4 + col]!;
  const scale = Math.hypot(r(0, 0), r(1, 0), r(2, 0));
  // R = Rz(roll) Rx(x) Ry(y), the same decomposition as the Python side.
  const x = Math.asin(Math.max(-1, Math.min(1, r(2, 1) / scale)));
  const y = Math.atan2(-r(2, 0), r(2, 2));
  const z = Math.atan2(-r(0, 1), r(1, 1));
  return { yaw: -deg(y) + 0, pitch: -deg(x) + 0, roll: deg(z) };
}

/**
 * The slot a measured yaw clearly belongs to, or null when unsure (then suggest nothing). MediaPipe
 * reads turned heads smaller than they are (about 39 for 45, 60 for 70), so the bands lean low.
 */
export function slotForYaw(yaw: number): PhotoSlot | null {
  const a = Math.abs(yaw);
  if (a <= 15) return "front";
  if (a >= 25 && a <= 52) return yaw < 0 ? "right45" : "left45";
  if (a >= 62 && a <= 105) return yaw < 0 ? "right90" : "left90";
  return null;
}
