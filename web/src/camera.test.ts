import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { cameraAvailable, guide, nextStreak, STREAK } from "./camera";
import { t } from "./strings";

const face = (yaw: number, extra: Partial<{ faceCount: number; brightness: number }> = {}): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 10, brightness: 0.5, ...extra });
const withCamera = { mediaDevices: { getUserMedia: async () => new MediaStream() } } as unknown as Navigator;

describe("cameraAvailable", () => {
  it("is on with the camera API on a secure page", () => expect(cameraAvailable(withCamera, true)).toBe(true));
  it("is off on a page without https", () => expect(cameraAvailable(withCamera, false)).toBe(false));
  it("is off when the browser has no camera API", () => expect(cameraAvailable({}, true)).toBe(false));
});

describe("guide", () => {
  it("counts a frame at the slot's angle", () => expect(guide(face(-40), "right45")).toEqual({ good: true, text: t.camHold }));
  it("asks for a face when none is found", () => {
    expect(guide(null, "front").text).toBe(t.camNoFace);
    expect(guide({ faceCount: 0 }, "front").text).toBe(t.camNoFace);
  });
  it("asks for one person only", () => expect(guide(face(0, { faceCount: 2 }), "front").text).toBe(t.camOneFace));
  it("asks for more light", () => expect(guide(face(0, { brightness: 0.1 }), "front").text).toBe(t.camDark));
  it("asks for less light", () => expect(guide(face(0, { brightness: 0.95 }), "front").text).toBe(t.camBright));
  it("says turn left when the head is not turned far enough for right45", () =>
    expect(guide(face(-10), "right45")).toEqual({ good: false, text: t.camTurnLeft }));
  it("says turn right when the head is turned too far to the left for front", () =>
    expect(guide(face(-30), "front").text).toBe(t.camTurnRight));
  it("says turn right for left90 when the head faces the camera", () => expect(guide(face(0), "left90").text).toBe(t.camTurnRight));
});

describe("nextStreak", () => {
  it(`shoots after ${STREAK} good readings in a row`, () =>
    expect([true, true, true].reduce(nextStreak, 0)).toBe(STREAK));
  it("starts over after a bad reading", () => expect([true, true, false, true].reduce(nextStreak, 0)).toBe(1));
});
