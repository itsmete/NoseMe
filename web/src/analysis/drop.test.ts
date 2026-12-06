import { describe, expect, it } from "vitest";
import type { Analysis } from "./analyze";
import { placeDrops, type DropItem } from "./drop";
import type { PhotoSlot } from "./pose";

const angles = { yaw: 0, pitch: 0, roll: 0 };
const face = (slot: PhotoSlot | null, sharpness = 10): Analysis => ({ faceCount: 1, angles, slot, sharpness, brightness: 0.5, faceFraction: 0.5, facePx: 800, centerX: 0.5 });
let n = 0;
const item = (analysis: Analysis | null, key = `k${n++}`, photo = true): DropItem => ({ key, photo, analysis });
const allEmpty = () => true;

describe("placeDrops", () => {
  it("puts each photo in the slot its head angle points to", () => {
    const plan = placeDrops([item(face("left45")), item(face("front"))], allEmpty);
    expect(plan.placed).toEqual([{ slot: "front", index: 1 }, { slot: "left45", index: 0 }]);
    expect(plan.unplaced).toEqual([]);
  });
  it("fills only empty slots", () => {
    const plan = placeDrops([item(face("front"))], (slot) => slot !== "front");
    expect(plan).toEqual({ placed: [], unplaced: [{ index: 0, reason: "taken" }] });
  });
  it("gives a slot to the sharpest photo, wherever it is in the list", () => {
    const plan = placeDrops([item(face("front", 5)), item(face("front", 9)), item(face("front", 7))], allEmpty);
    expect(plan.placed).toEqual([{ slot: "front", index: 1 }]);
    expect(plan.unplaced).toEqual([{ index: 0, reason: "sharper" }, { index: 2, reason: "sharper" }]);
  });
  it("keeps the first of two equally sharp photos", () => {
    const plan = placeDrops([item(face("front", 5)), item(face("front", 5))], allEmpty);
    expect(plan.placed).toEqual([{ slot: "front", index: 0 }]);
  });
  it("lists the same file dropped twice as a duplicate", () => {
    const plan = placeDrops([item(face("front"), "same"), item(face("front"), "same")], allEmpty);
    expect(plan.unplaced).toEqual([{ index: 1, reason: "duplicate" }]);
  });
  it.each([
    ["notPhoto", item(null, undefined, false)],
    ["unreadable", item(null)],
    ["noModel", { ...item(null), noModel: true }],
    ["noFace", item({ faceCount: 0 })],
    ["unsure", item(face(null))],
  ] as const)("gives the reason %s for a file it cannot place", (reason, it) =>
    expect(placeDrops([it], allEmpty)).toEqual({ placed: [], unplaced: [{ index: 0, reason }] }));
});
