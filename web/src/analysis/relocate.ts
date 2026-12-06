// A photo in the wrong slot gets a suggestion, never a silent change: move it, or swap the two photos.
import type { Slot } from "../types";
import type { PhotoSlot } from "./pose";

export interface Suggestion { from: PhotoSlot; to: PhotoSlot; swap: boolean }

/**
 * `measured` is the slot the head angle points to (null when unsure). `filled` says which slots hold a photo
 * on the server, `held` which of them this tab still has the file for. No suggestion when unsure, already
 * right, when the other photo clearly sits correctly, or when a swap needs a file lost in a reload.
 */
export function suggestMove(
  from: PhotoSlot, measured: PhotoSlot | null | undefined, filled: (slot: Slot) => boolean,
  measuredOf: (slot: PhotoSlot) => PhotoSlot | null | undefined, held: (slot: Slot) => boolean = filled,
): Suggestion | null {
  if (!measured || measured === from) return null;
  const swap = filled(measured);
  if (swap && measuredOf(measured) === measured) return null; // that slot already has a right photo
  if (swap && !held(measured)) return null; // its file is gone after a reload: we cannot put it back
  return { from, to: measured, swap };
}

export interface Slots {
  upload(slot: PhotoSlot, file: File): Promise<void>;
  remove(slot: PhotoSlot): Promise<void>;
  file(slot: PhotoSlot): File | undefined;
}

/** The two files as they are now. A retry after a failed swap must upload these, not what the first try left in the
 *  slots: the target already holds the moving file then, and it would go to both (DK code check C). */
export function frozenFiles({ from, to }: Suggestion, file: (slot: PhotoSlot) => File | undefined): (slot: PhotoSlot) => File | undefined {
  const keep = new Map([[from, file(from)], [to, file(to)]]);
  return (slot) => (keep.has(slot) ? keep.get(slot) : file(slot));
}

/** The target is written before the source is emptied, so a failure never loses a photo. */
export async function applyMove({ from, to, swap }: Suggestion, slots: Slots): Promise<void> {
  const moving = slots.file(from);
  const other = swap ? slots.file(to) : undefined;
  if (!moving || (swap && !other)) return;
  await slots.upload(to, moving);
  if (other) await slots.upload(from, other);
  else await slots.remove(from);
}
