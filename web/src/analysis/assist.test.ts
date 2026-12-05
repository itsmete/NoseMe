import { describe, expect, it } from "vitest";
import { ApiError } from "../api";
import type { Analysis } from "./analyze";
import { frameAngle, frameTimes, frameWanted, nearestFrame, readableFrames, retryable, retryPending } from "./assist";
import type { PhotoSlot } from "./pose";

const angles = { yaw: 0, pitch: 0, roll: 0 };
const face = (slot: PhotoSlot | null, sharpness: number, faceCount = 1): Analysis =>
  ({ faceCount, angles, slot, sharpness, brightness: 0.5, faceFraction: 0.5, facePx: 800 });
const atYaw = (yaw: number): Analysis => ({ ...face(null, 10), angles: { yaw, pitch: 0, roll: 0 } } as Analysis);

describe("frameWanted", () => {
  it("offers a frame for an empty photo slot", () => expect(frameWanted("left90", false, [])).toBe(true));
  it("offers a frame for a blurry photo", () => expect(frameWanted("front", true, ["blurry"])).toBe(true));
  it("does not offer one for a good photo", () => expect(frameWanted("front", true, ["too_dark"])).toBe(false));
  it("never offers one for the video slot", () => expect(frameWanted("video", false, [])).toBe(false));
  it("offers a frame for any photo marked unusable", () => expect(frameWanted("left45", true, ["wrong_pose"], true)).toBe(true));
});

describe("frameTimes", () => {
  it("spreads the moments evenly and skips both ends", () => expect(frameTimes(10, 4)).toEqual([2, 4, 6, 8]));
  it("gives nothing when the length is unknown", () => {
    expect(frameTimes(0, 4)).toEqual([]);
    expect(frameTimes(Number.NaN, 4)).toEqual([]);
  });
});

describe("nearestFrame", () => {
  it("preselects the frame nearest the target angle, not the sharpest", () =>
    expect(nearestFrame([atYaw(-20), atYaw(-41), atYaw(-60)], "right45")).toBe(1));
  it("reads the sign: a left turn is far from right45", () => expect(nearestFrame([atYaw(44), atYaw(-30)], "right45")).toBe(1));
  it("skips frames whose angle cannot be read", () => expect(nearestFrame([null, { faceCount: 0 }, atYaw(3)], "front")).toBe(2));
  it("gives nothing when no angle can be read", () => expect(nearestFrame([null, { faceCount: 0 }], "front")).toBeNull());
});

describe("readableFrames", () => {
  it("keeps only frames with an angle for the strip", () => expect(readableFrames([atYaw(0), null, { faceCount: 0 }, atYaw(9)])).toEqual([0, 3]));
});

describe("frameAngle", () => {
  it("shows whole degrees and ticks within 5 degrees", () => expect(frameAngle(-41.4, "right45")).toEqual({ deg: 41, target: 45, close: true }));
  it("does not tick at 6 degrees off", () => expect(frameAngle(-39, "right45").close).toBe(false));
  it("does not tick the wrong side", () => expect(frameAngle(45, "right45").close).toBe(false));
});

describe("retryPending", () => {
  it("blocks the start while a slot waits for a retry", () => expect(retryPending([{}, { retry: () => {} }])).toBe(true));
  it("lets it go when nothing waits", () => expect(retryPending([{}, {}])).toBe(false));
});

describe("retryable", () => {
  it("retries a lost connection", () => expect(retryable(new ApiError("network", "x"))).toBe(true));
  it("does not retry an answer from the server", () => expect(retryable(new ApiError("file_too_large", "x", 413))).toBe(false));
  it("does not retry other errors", () => expect(retryable(new Error("x"))).toBe(false));
});
