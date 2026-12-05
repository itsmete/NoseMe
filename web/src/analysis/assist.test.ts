import { describe, expect, it } from "vitest";
import { ApiError } from "../api";
import type { Analysis } from "./analyze";
import { bestFrame, frameTimes, frameWanted, retryable } from "./assist";
import type { PhotoSlot } from "./pose";

const angles = { yaw: 0, pitch: 0, roll: 0 };
const face = (slot: PhotoSlot | null, sharpness: number, faceCount = 1): Analysis =>
  ({ faceCount, angles, slot, sharpness, brightness: 0.5, faceFraction: 0.5, facePx: 800 });

describe("frameWanted", () => {
  it("offers a frame for an empty photo slot", () => expect(frameWanted("left90", false, [])).toBe(true));
  it("offers a frame for a blurry photo", () => expect(frameWanted("front", true, ["blurry"])).toBe(true));
  it("does not offer one for a good photo", () => expect(frameWanted("front", true, ["too_dark"])).toBe(false));
  it("never offers one for the video slot", () => expect(frameWanted("video", false, [])).toBe(false));
});

describe("frameTimes", () => {
  it("spreads the moments evenly and skips both ends", () => expect(frameTimes(10, 4)).toEqual([2, 4, 6, 8]));
  it("gives nothing when the length is unknown", () => {
    expect(frameTimes(0, 4)).toEqual([]);
    expect(frameTimes(Number.NaN, 4)).toEqual([]);
  });
});

describe("bestFrame", () => {
  it("picks the sharpest frame with the right angle", () =>
    expect(bestFrame([{ time: 1, analysis: face("front", 5) }, { time: 2, analysis: face("front", 9) },
      { time: 3, analysis: face("left45", 20) }], "front")).toBe(2));
  it("skips frames with more than one face", () =>
    expect(bestFrame([{ time: 1, analysis: face("front", 9, 2) }], "front")).toBeNull());
  it("gives nothing when no frame matches or the angle is unsure", () =>
    expect(bestFrame([{ time: 1, analysis: face(null, 9) }, { time: 2, analysis: { faceCount: 0 } },
      { time: 3, analysis: null }], "front")).toBeNull());
});

describe("retryable", () => {
  it("retries a lost connection", () => expect(retryable(new ApiError("network", "x"))).toBe(true));
  it("does not retry an answer from the server", () => expect(retryable(new ApiError("file_too_large", "x", 413))).toBe(false));
  it("does not retry other errors", () => expect(retryable(new Error("x"))).toBe(false));
});
