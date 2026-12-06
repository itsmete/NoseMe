import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../api";
import type { Analysis } from "./analyze";
import { FRAME_WAIT_MS, frameAngle, frameTimes, frameWanted, nearestFrame, readableFrames, retryable, retryPending, videoFrames } from "./assist";
import type { PhotoSlot } from "./pose";

const angles = { yaw: 0, pitch: 0, roll: 0 };
const face = (slot: PhotoSlot | null, sharpness: number, faceCount = 1): Analysis =>
  ({ faceCount, angles, slot, sharpness, brightness: 0.5, faceFraction: 0.5, facePx: 800, centerX: 0.5 });
const atYaw = (yaw: number): Analysis => ({ ...face(null, 10), angles: { yaw, pitch: 0, roll: 0 } } as Analysis);

describe("frameWanted", () => {
  it("offers a frame for an empty required slot", () => expect(frameWanted("right45", false, [])).toBe(true));
  it("offers a frame for a required photo with any warning", () =>
    expect([frameWanted("front", true, ["blurry"]), frameWanted("front", true, ["too_dark"])]).toEqual([true, true]));
  it("does not offer one for a good required photo", () => expect(frameWanted("front", true, [])).toBe(false));
  it("offers one for an empty or weak profile too (MC via TM)", () =>
    expect([frameWanted("left90", false, []), frameWanted("right90", true, ["blurry"]), frameWanted("right90", true, [])]).toEqual([true, true, false]));
  it("never offers one for the video slot", () => expect(frameWanted("video", false, [])).toBe(false));
  it("offers a frame for any required photo marked unusable", () => expect(frameWanted("left45", true, ["wrong_pose"], true)).toBe(true));
  it("does not offer the same video twice", () => expect(frameWanted("front", false, [], false, true)).toBe(false));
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
  it("aims at the measured 39, not 45: -36 beats -49 for right45", () => expect(nearestFrame([atYaw(-49), atYaw(-36)], "right45")).toBe(1));
  it("gives nothing when no angle can be read", () => expect(nearestFrame([null, { faceCount: 0 }], "front")).toBeNull());
});

describe("readableFrames", () => {
  it("keeps only frames with an angle for the strip", () => expect(readableFrames([atYaw(0), null, { faceCount: 0 }, atYaw(9)])).toEqual([0, 3]));
});

describe("frameAngle", () => {
  it("shows the real turn in whole degrees and ticks within 5 degrees", () => expect(frameAngle(-41.4, "right45")).toEqual({ deg: 48, target: 45, close: true }));
  it("does not tick at 6 degrees off the measured 39", () => expect(frameAngle(-33, "right45").close).toBe(false));
  it("ticks the measured 39 for right45, as the capture guide does", () => expect(frameAngle(-39, "right45")).toEqual({ deg: 45, target: 45, close: true }));
  it("does not tick the wrong side", () => expect(frameAngle(45, "right45").close).toBe(false));
  it("marks a frame turned the other way, so it never reads as the target", () => expect(frameAngle(39, "right45").otherSide).toBe(true));
  it("marks no side on the front or near the middle", () => expect([frameAngle(30, "front"), frameAngle(8, "right45")].map((a) => a.otherSide)).toEqual([undefined, undefined]));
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

/** A video element that loads (or not) and never answers a seek, like a codec the browser cannot play. */
function stuckVideo(loads: boolean) {
  const video = { videoWidth: 4, videoHeight: 4, currentTime: 0, onerror: null, onseeked: null, removeAttribute: vi.fn(),
    set onloadeddata(ok: () => void) { if (loads) queueMicrotask(ok); } };
  vi.stubGlobal("document", { createElement: (tag: string) => (tag === "video" ? video : {}) });
  vi.stubGlobal("URL", { createObjectURL: () => "blob:x", revokeObjectURL: vi.fn() });
  return video;
}

async function giveUp(loads: boolean) {
  vi.useFakeTimers();
  const video = stuckVideo(loads);
  const result = expect(videoFrames(new Blob(), [0, 1])).rejects.toThrow("timeout");
  await vi.advanceTimersByTimeAsync(FRAME_WAIT_MS);
  await result;
  return video;
}

describe("videoFrames", () => {
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

  it("gives up on a video that never loads", async () => {
    const video = await giveUp(false);
    expect(video.removeAttribute).toHaveBeenCalledWith("src");
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:x");
  });

  it("gives up on a video that loads but never seeks", async () => {
    const video = await giveUp(true);
    expect(video.currentTime).toBe(0);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:x");
  });
});
