import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { captureChecks } from "./capture";
import { autoReady, finderClass, liveButtons, liveHint, ringCue } from "./card-camera";
import { t } from "./strings";

const face = (yaw: number, more: Partial<{ faceCount: number; brightness: number; sharpness: number }> = {}): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5, ...more });
const none: Analysis = { faceCount: 0 };

describe("the automatic shot in the card and the sheet", () => {
  it("is ready on a front view that passes every check on a sharp frame", () => expect(autoReady(captureChecks(face(0), "front"), true, "front")).toBe(true));
  it("waits on a blurred frame", () => expect(autoReady(captureChecks(face(0), "front"), false, "front")).toBe(false));
  it("waits while the 45° turn is short of its measured target", () => expect(autoReady(captureChecks(face(-20), "right45"), true, "right45")).toBe(false));
  it("is ready at the measured 45° (about 39°)", () => expect(autoReady(captureChecks(face(-39), "right45"), true, "right45")).toBe(true));
  it("never shoots a profile by itself", () => expect(autoReady(captureChecks(face(-70), "right90"), true, "right90")).toBe(false));
  it("never shoots an extra by itself, whatever the angle", () => expect(autoReady(captureChecks(face(12), "extra"), true, "extra")).toBe(false));
});

describe("the ring's cue", () => {
  it("lights the left of the mirror when the head must turn left", () => expect(ringCue(face(20), "front", 0, false)).toEqual({ at: 270, half: 45 }));
  it("lights the right when it must turn right", () => expect(ringCue(face(-4 - 39 - 2), "right45", 0, false).at).toBe(90));
  it("narrows as the angle closes in", () => expect(ringCue(face(-39 + 8), "right45", 0, false)).toEqual({ at: 270, half: 20 }));
  it("is off within 5° of the target", () => expect(ringCue(face(3), "front", 0, false).half).toBe(0));
  it("is off on a shot under review", () => expect(ringCue(face(20), "front", 0, true).half).toBe(0));
  it("keeps a profile's turn side lit while no face is read", () => expect(ringCue(none, "left90", 0, false)).toEqual({ at: 90, half: 45 }));
  it("is off on a profile already reached", () => expect(ringCue(none, "left90", 50, false).half).toBe(0));
  it("has none for an extra", () => expect(ringCue(face(30), "extra", 0, false).half).toBe(0));
});

describe("the finder's state", () => {
  it("shows a shot under review above all", () => expect(finderClass({ shot: true, ready: true, holding: true })).toBe("review"));
  it("lights every tick and sweeps during the hold", () => expect(finderClass({ shot: false, ready: true, holding: true })).toBe("ready sweep"));
  it("is plain while aiming", () => expect(finderClass({ shot: false, ready: false, holding: false })).toBe(""));
});

describe("the live hint", () => {
  const hint = (seen: Analysis | null, aim: "front" | "right90" | "extra", o: Partial<{ shot: boolean; holding: boolean; sharp: boolean; turned: number }> = {}) =>
    liveHint({ shot: false, holding: false, sharp: true, turned: 0, ...o, aim, seen, checks: captureChecks(seen, aim) });
  it("says nothing over a shot", () => expect(hint(face(0), "front", { shot: true })).toBe(""));
  it("says Böyle kalın during the hold", () => expect(hint(face(0), "front", { holding: true })).toBe(t.camHold));
  it("asks to face the camera when no face is read", () => expect(hint(none, "front")).toBe(t.camNoFace));
  it("tells a profile that Çek works without a face", () => expect(hint(none, "right90")).toBe(t.camProfile));
  it("says a profile reached when it is lost far round", () => expect(hint(none, "right90", { turned: 50 })).toBe(t.tipFullProfile));
  it("asks one person only", () => expect(hint(face(0, { faceCount: 2 }), "front")).toBe(t.tipOne));
  it("says which way to turn", () => expect(hint(face(20), "front")).toBe(t.tipTurn("sola")));
  it("asks to keep still on a blurred frame that passes the rest", () => expect(hint(face(0), "front", { sharp: false })).toBe(t.camSteady));
  it("leaves the line empty when all is well, the lead says the rest", () => expect(hint(face(0), "front")).toBe(""));
});

describe("the camera's buttons", () => {
  it("offers Çek, Klasörden seç and Kamerayı kapat in the card", () => expect(liveButtons("card", false, true)).toEqual(["shoot", "file", "off"]));
  it("offers Kullan and Yeniden çek over a shot in the card", () => expect(liveButtons("card", true, true)).toEqual(["use", "retake"]));
  it("offers Vazgeç, Klasörden seç and Çek in the sheet", () => expect(liveButtons("sheet", false, true)).toEqual(["cancel", "file", "shoot"]));
  it("drops Çek in the sheet without a camera", () => expect(liveButtons("sheet", false, false)).toEqual(["cancel", "file"]));
  it("puts Kullan last in the sheet's foot", () => expect(liveButtons("sheet", true, true)).toEqual(["retake", "use"]));
});
