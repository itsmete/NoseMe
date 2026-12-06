// Several photos dropped at once: propose a slot for each by head angle. Nothing uploads before the person
// confirms; the server QC stays the judge.
import { SLOTS, type Slot } from "../types";
import type { Analysis } from "./analyze";
import type { PhotoSlot } from "./pose";

export type DropReason = "duplicate" | "notPhoto" | "unreadable" | "noModel" | "noFace" | "unsure" | "taken" | "sharper";

export interface DropItem {
  /** Same content, same key (a hash of the bytes). */
  key: string;
  photo: boolean;
  analysis: Analysis | null;
  /** The face model could not load: the photo is fine, the angle just cannot be read here. */
  noModel?: boolean;
}

export interface DropPlan {
  placed: { slot: PhotoSlot; index: number }[];
  unplaced: { index: number; reason: DropReason }[];
}

/** `empty` says which slots hold no photo yet: only those are filled. The sharpest photo wins a slot. */
export function placeDrops(items: DropItem[], empty: (slot: Slot) => boolean): DropPlan {
  const unplaced: DropPlan["unplaced"] = [];
  const best = new Map<PhotoSlot, { index: number; sharpness: number }>();
  const seen = new Set<string>();
  items.forEach((item, index) => {
    const skip = (reason: DropReason) => void unplaced.push({ index, reason });
    if (seen.has(item.key)) return skip("duplicate");
    seen.add(item.key);
    const a = item.analysis;
    if (!item.photo) return skip("notPhoto");
    if (item.noModel) return skip("noModel");
    if (!a) return skip("unreadable");
    if (!("slot" in a)) return skip("noFace");
    if (!a.slot) return skip("unsure");
    if (!empty(a.slot)) return skip("taken");
    const held = best.get(a.slot);
    if (held && held.sharpness >= a.sharpness) return skip("sharper");
    if (held) unplaced.push({ index: held.index, reason: "sharper" });
    best.set(a.slot, { index, sharpness: a.sharpness });
  });
  const placed = SLOTS.flatMap((slot) => {
    const won = best.get(slot as PhotoSlot);
    return won ? [{ slot: slot as PhotoSlot, index: won.index }] : [];
  });
  return { placed, unplaced: unplaced.sort((x, y) => x.index - y.index) };
}
