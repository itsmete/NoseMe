import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { advice, fullProfile, aimState, allPass, captureChecks, checkRows, guideEnd, missingProfiles, nextShot, ringSvg, shotCount, shotList, recentBest, sharpOk, SHOTS, skippable, turnCue } from "./capture";
import { slotText, t } from "./strings";

type Extra = Partial<{ faceCount: number; brightness: number; faceFraction: number; facePx: number; centerX: number }>;
const face = (yaw: number, extra: Extra = {}): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5, ...extra });

describe("the full run (DECISIONS row 35)", () => {
  it("goes front, right 45, left 45, then right and left profile", () =>
    expect(SHOTS).toEqual(["front", "right45", "left45", "right90", "left90"]));
  it("steps one by one and ends after the left profile", () => {
    expect([0, 1, 2, 3].map((i) => nextShot(i))).toEqual([1, 2, 3, 4]);
    expect(nextShot(4)).toBeNull();
  });
  it("counts the required shots out of five", () => expect(shotCount(undefined, 1)).toBe("2 / 5"));
  it("marks each profile as suggested in the count", () =>
    expect([3, 4].map((i) => shotCount(undefined, i))).toEqual([`4 / 5 · ${t.capSuggested}`, `5 / 5 · ${t.capSuggested}`]));
  it("lets only the profiles be skipped", () =>
    expect(SHOTS.map((s) => skippable(s))).toEqual([false, false, false, true, true]));
  it("never offers Atla for one slot from upload", () => expect(skippable("right90", "right90")).toBe(false));
  it("names both profiles when the shot waits for Kullan", () =>
    expect([t.capViews.right90, t.capViews.left90]).toEqual([slotText.right90.label, slotText.left90.label]));
});

describe("the line upload shows after the run (DECISIONS row 35)", () => {
  const f = () => new File(["x"], "x.jpg");
  const three = () => ({ front: f(), right45: f(), left45: f() });
  it("says Profil yok when both profiles were skipped", () =>
    expect(missingProfiles(three())).toBe("Profil yok: burun profili daha az doğru olur."));
  it("names the one profile that is missing", () =>
    expect(missingProfiles({ ...three(), right90: f() })).toBe(`${slotText.left90.label} yok: burun profili daha az doğru olur.`));
  it("says nothing when both profiles are in", () => expect(missingProfiles({ ...three(), right90: f(), left90: f() })).toBeNull());
  it("says nothing while a required shot is missing, as upload shows the empty slot", () =>
    expect(missingProfiles({ front: f(), right45: f() })).toBeNull());
  it("says nothing after one slot from upload", () => expect(missingProfiles(three(), "front")).toBeNull());
});

describe("one slot from upload's Çek on a phone (design #336)", () => {
  it("takes only that slot", () => expect(shotList("right90")).toEqual(["right90"]));
  it("takes the full run without a slot", () => expect(shotList()).toBe(SHOTS));
  it("ends after its one shot", () => expect(nextShot(0, shotList("left45").length)).toBeNull());
  it("names the slot at the top instead of counting", () => expect(shotCount("right90", 0)).toBe(slotText.right90.label));
  it("uploads the kept shot into its slot on Kullan", () => {
    const file = new File(["x"], "right90-camera.jpg");
    expect(guideEnd({ right90: file }, "right90")).toEqual({ kind: "keep", file });
  });
  it("shows the refusal when the camera is refused", () => expect(guideEnd({}, "front", t.camDenied)).toEqual({ kind: "notice", text: t.camDenied }));
  it("goes back to the slot's Çek on Vazgeç", () => expect(guideEnd({}, "front")).toEqual({ kind: "back" }));
  it("keeps an extra's shot for the extras", () => {
    const file = new File(["x"], "extra-camera.jpg");
    expect(guideEnd({ extra: file }, "extra")).toEqual({ kind: "keep", file });
  });
  it("has a guide line for every photo slot", () =>
    expect(["front", "right45", "left45", "right90", "left90"].every((s) => t.capGuides[s])).toBe(true));
});

describe("an extra from any angle (design #342)", () => {
  it("passes the angle at any yaw once a face is read", () => expect([-60, 0, 25].map((y) => captureChecks(face(y), "extra").angle)).toEqual([true, true, true]));
  it("fails the angle when no face is read", () => expect(captureChecks(null, "extra").angle).toBe(false));
  it("is named Ek fotoğraf at the top", () => expect(shotCount("extra", 0)).toBe(t.extras.asExtra));
  it("says any angle in its angle row", () => expect(checkRows(captureChecks(face(10), "extra"), "extra")[2]).toEqual({ state: "ok", text: t.capAnyAngle }));
  it("has no turn cue", () => expect(turnCue(face(60), "extra").half).toBe(0));
});

describe("a full profile (design #342)", () => {
  it("says only Tam profil, as info, while no face is found", () =>
    expect(checkRows(captureChecks(null, "right90"), "right90")).toEqual([{ state: "info", text: t.capFullProfile }]));
  it("adds light and centre once a face is found, and never one-face", () =>
    expect(checkRows(captureChecks(face(-70), "right90"), "right90")).toEqual([{ state: "ok", text: t.capLight },
      { state: "ok", text: t.capCenter }, { state: "info", text: t.capFullProfile }]));
  it("never starts the automatic hold, even when every check passes", () => expect(aimState(captureChecks(face(-70), "right90"), true, "right90").ready).toBe(false));
  it("lights the turn side while the face is not read: left for right90, right for left90", () =>
    expect([turnCue(null, "right90"), turnCue({ faceCount: 0 }, "left90")]).toEqual([{ at: 270, half: 45 }, { at: 90, half: 45 }]));
  it("narrows the arc as a read profile closes in", () => expect(turnCue(face(-58), "right90")).toEqual({ at: 270, half: 30 }));
});

describe("sharpOk", () => {
  it("passes the server's limit of 10 on a sharp camera", () => expect([sharpOk(10, 25), sharpOk(9.9, 25)]).toEqual([true, false]));
  it("passes a soft webcam held still: 6.3 when its best is 6.4", () => expect(sharpOk(6.3, 6.4)).toBe(true));
  it("still catches motion blur on a soft webcam: under 80 % of its best", () => expect(sharpOk(5, 6.4)).toBe(false));
  it("never passes a steadily blurry camera: under the floor of 5", () => expect([sharpOk(4.9, 4.9), sharpOk(3, 3)]).toEqual([false, false]));
  it("compares with the last 2 s only, so a sharper front view earlier does not block a 45° turn", () => {
    const recent: { at: number; s: number }[] = [];
    recentBest(recent, 0, 8.5); // front
    expect(recentBest(recent, 2500, 6.3)).toBe(6.3); // at 45°, 2.5 s later
  });
  it("keeps the best of the last 2 s", () => {
    const recent: { at: number; s: number }[] = [];
    recentBest(recent, 0, 6.4);
    expect(recentBest(recent, 1000, 4)).toBe(6.4);
  });
});

describe("turnCue", () => {
  it("lights the left when the head must turn left (right 45 from the front)", () => expect(turnCue(face(0), "right45")).toEqual({ at: 270, half: 45 }));
  it("lights the right when the head must turn right (left 45 from the front)", () => expect(turnCue(face(0), "left45").at).toBe(90));
  it("narrows as the angle closes in: 2.5° of arc per degree off", () => expect(turnCue(face(-31), "right45").half).toBe(20));
  it("is gone once the angle passes", () => expect(turnCue(face(-35), "right45").half).toBe(0));
  it("is gone when no face is read", () => expect(turnCue(null, "front").half).toBe(0));
});

describe("ringSvg", () => {
  const ticks = (svg: string) => svg.match(/<line /g)!.length;
  const lit = (svg: string) => (svg.match(/class="tk cue"/g) ?? []).length;
  it("draws 60 ticks", () => expect(ticks(ringSvg(400, 600, { at: 0, half: 0 }))).toBe(60));
  it("lights none without a cue", () => expect(lit(ringSvg(400, 600, { at: 270, half: 0 }))).toBe(0));
  it("lights the ticks within the arc: 45° each side of the left is 15 ticks", () => expect(lit(ringSvg(400, 600, { at: 270, half: 45 }))).toBe(15));
  it("lights the left ticks for a cue at 270 (x left of the middle)", () => {
    const xs = [...ringSvg(400, 600, { at: 270, half: 12 }).matchAll(/class="tk cue"[^>]*x1="([\d.]+)"/g)].map((m) => Number(m[1]));
    expect(xs.length).toBe(5);
    expect(xs.every((x) => x < 200)).toBe(true);
  });
  it("numbers the ticks for the clockwise sweep", () => expect(ringSvg(400, 600, { at: 0, half: 0 })).toContain("--i:59"));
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
  it("shows the real turn without sign, so the target number is a tick", () => expect(captureChecks(face(-39), "right45")).toMatchObject({ yaw: 45, angle: true }));
  it("shows more than the target past the accepted range", () => expect(captureChecks(face(-45), "right45")).toMatchObject({ yaw: 52, angle: false }));
  it("asks for the other side instead of showing the target number", () =>
    expect(checkRows(captureChecks(face(39), "right45"), "right45")[2]).toEqual({ state: "warning", text: t.capOtherSide(45) }));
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

describe("advice (the one thing to do next)", () => {
  it("asks to come closer when the face is small", () => expect(advice(face(0, { faceFraction: 0.2 }), "front", 0)).toBe(t.tipCloser));
  it("moves a face left of the frame's middle to the person's left", () => expect(advice(face(0, { centerX: 0.2 }), "front", 0)).toBe(t.tipMove("sola")));
  it("turns further left for right 45, back right once past it", () => {
    expect(advice(face(-20), "right45", 20)).toBe(t.tipTurn("sola"));
    expect(advice(face(-55), "right45", 55)).toBe(t.tipTurn("sağa"));
  });
  it("says the other side when turned the wrong way", () => expect(advice(face(30), "right90", -30)).toBe(t.tipOtherSide("sola")));
  it("says nothing more on target", () => expect(advice(face(-39), "right45", 39)).toBeNull());
  it("keeps the guide's own line before any face", () => expect(advice(null, "left90", 0)).toBeNull());
});

describe("fullProfile", () => {
  it("is reached when read far enough round", () => expect(fullProfile(face(-63), "right90", 63)).toBe(true));
  it("is reached when the face is lost while well turned", () => {
    expect(fullProfile({ faceCount: 0 }, "left90", 50)).toBe(true);
    expect(advice(null, "left90", 50)).toBe(t.tipFullProfile);
  });
  it("is not reached when the face is lost early or on the other side", () =>
    expect([20, -60].map((turned) => fullProfile(null, "left90", turned))).toEqual([false, false]));
  it("ticks the profile row", () => expect(checkRows(captureChecks(null, "right90"), "right90", true)).toEqual([{ state: "ok", text: t.capFullProfile }]));
});
