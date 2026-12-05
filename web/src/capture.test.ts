import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { aimState, allPass, captureChecks, guideEnd, nextShot, shotCount, shotList, SHOTS, slotUsesGuide } from "./capture";
import { slotText, t } from "./strings";

type Extra = Partial<{ faceCount: number; brightness: number; faceFraction: number; facePx: number; centerX: number }>;
const face = (yaw: number, extra: Extra = {}): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5, ...extra });

describe("the three shots", () => {
  it("go front, right 45, left 45", () => expect(SHOTS).toEqual(["front", "right45", "left45"]));
  it("step one by one and end after the third", () => {
    expect(nextShot(0)).toBe(1);
    expect(nextShot(1)).toBe(2);
    expect(nextShot(2)).toBeNull();
  });
});

describe("one slot from upload's Çek on a phone (design #336)", () => {
  it("takes only that slot", () => expect(shotList("right90")).toEqual(["right90"]));
  it("takes the three required shots without a slot", () => expect(shotList()).toBe(SHOTS));
  it("ends after its one shot", () => expect(nextShot(0, shotList("left45").length)).toBeNull());
  it("names the slot at the top instead of counting", () => expect(shotCount("right90", 0)).toBe(slotText.right90.label));
  it("counts the three shots without a slot", () => expect(shotCount(undefined, 1)).toBe("2 / 3"));
  it("opens from a slot's Çek on a coarse pointer only", () => expect([slotUsesGuide(true), slotUsesGuide(false)]).toEqual([true, false]));
  it("uploads the kept shot into its slot on Kullan", () => {
    const file = new File(["x"], "right90-camera.jpg");
    expect(guideEnd({ right90: file }, "right90")).toEqual({ kind: "keep", file });
  });
  it("shows the refusal when the camera is refused", () => expect(guideEnd({}, "front", t.camDenied)).toEqual({ kind: "notice", text: t.camDenied }));
  it("goes back to the slot's Çek on Vazgeç", () => expect(guideEnd({}, "front")).toEqual({ kind: "back" }));
  it("has a guide line for every photo slot", () =>
    expect(["front", "right45", "left45", "right90", "left90"].every((s) => t.capGuides[s])).toBe(true));
});

describe("captureChecks", () => {
  it("passes all four on a centered, lit, single face at the target", () => expect(allPass(captureChecks(face(0), "front"))).toBe(true));
  it("fails all when no face is found", () =>
    expect(captureChecks({ faceCount: 0 }, "front")).toEqual({ light: false, center: false, angle: false, one: false, yaw: null }));
  it("fails all when the frame could not be read", () => expect(allPass(captureChecks(null, "front"))).toBe(false));
  it("takes right 45 as a negative yaw, read about 39 by MediaPipe", () => expect(captureChecks(face(-39), "right45").angle).toBe(true));
  it("accepts 5 degrees off the measured target", () => expect(captureChecks(face(-44), "right45").angle).toBe(true));
  it("refuses 6 degrees off the measured target", () => expect(captureChecks(face(-45), "right45").angle).toBe(false));
  it("refuses the other side's angle", () => expect(captureChecks(face(45), "right45").angle).toBe(false));
  it("shows the angle as a whole number without sign", () => expect(captureChecks(face(-44.6), "right45").yaw).toBe(45));
  it("fails the light check when too dark or too bright", () => {
    expect(captureChecks(face(0, { brightness: 0.2 }), "front").light).toBe(false);
    expect(captureChecks(face(0, { brightness: 0.9 }), "front").light).toBe(false);
  });
  it("passes the light check at both limits", () =>
    expect([0.25, 0.85].map((brightness) => captureChecks(face(0, { brightness }), "front").light)).toEqual([true, true]));
  it("keeps a face up to 0.15 off the middle centered", () =>
    expect([0.351, 0.349].map((centerX) => captureChecks(face(0, { centerX }), "front").center)).toEqual([true, false]));
  it("fails centered when the face is off to a side", () => expect(captureChecks(face(0, { centerX: 0.7 }), "front").center).toBe(false));
  it("fails centered when the face is too small", () => expect(captureChecks(face(0, { faceFraction: 0.2 }), "front").center).toBe(false));
  it("fails one face with two people", () => expect(captureChecks(face(0, { faceCount: 2 }), "front").one).toBe(false));
  it("keeps the shutter grey when only one check fails", () =>
    expect(allPass(captureChecks(face(0, { brightness: 0.1 }), "front"))).toBe(false));
});

describe("aimState", () => {
  const pass = captureChecks(face(0), "front");
  it("is ready with the slot's guidance when every row passes on a sharp frame", () =>
    expect(aimState(pass, true, "front")).toEqual({ ready: true, line: t.capGuides.front }));
  it("asks to keep still and is not ready when every row passes on a blurred frame", () =>
    expect(aimState(pass, false, "front")).toEqual({ ready: false, line: t.camSteady }));
  it("keeps the slot's guidance and is not ready when a row fails", () => {
    const dark = captureChecks(face(0, { brightness: 0.1 }), "front");
    expect(aimState(dark, true, "front")).toEqual({ ready: false, line: t.capGuides.front });
    expect(aimState(dark, false, "front")).toEqual({ ready: false, line: t.capGuides.front });
  });
});
