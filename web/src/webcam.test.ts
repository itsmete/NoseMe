import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { aimLine, autoText, cameraAvailable, cameraKey, guide, lastingRefusal, requestCamera, shutterLeads } from "./webcam";
import { t } from "./strings";

type Extra = Partial<{ faceCount: number; brightness: number; sharpness: number; faceFraction: number; facePx: number }>;
const face = (yaw: number, extra: Extra = {}): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5, ...extra });
const withCamera = { mediaDevices: { getUserMedia: async () => new MediaStream() } } as unknown as Navigator;

describe("cameraAvailable", () => {
  it("is on with the camera API on a secure page", () => expect(cameraAvailable(withCamera, true)).toBe(true));
  it("is off on a page without https", () => expect(cameraAvailable(withCamera, false)).toBe(false));
  it("is off when the browser has no camera API", () => expect(cameraAvailable({}, true)).toBe(false));
  it("is off in this tab once the browser refused the camera", async () => {
    const state = { refused: false };
    const refusing = { mediaDevices: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) } } as unknown as Navigator;
    await expect(requestCamera({ video: true }, refusing, state)).rejects.toThrow("denied");
    expect(cameraAvailable(withCamera, true, state)).toBe(false);
  });
  it("stays on after a temporary error such as another app holding the camera", async () => {
    const state = { refused: false };
    const busy = { mediaDevices: { getUserMedia: () => Promise.reject(new DOMException("busy", "NotReadableError")) } } as unknown as Navigator;
    await expect(requestCamera({ video: true }, busy, state)).rejects.toThrow("busy");
    expect(cameraAvailable(withCamera, true, state)).toBe(true);
  });
  it.each(["NotAllowedError", "SecurityError", "NotFoundError", "OverconstrainedError"])("remembers %s as lasting", (name) =>
    expect(lastingRefusal(new DOMException("x", name))).toBe(true));
  it.each(["NotReadableError", "AbortError", "TypeError"])("does not remember %s", (name) =>
    expect(lastingRefusal(new DOMException("x", name))).toBe(false));
  it("stays on when the camera was granted", async () => {
    const state = { refused: false };
    const granting = { mediaDevices: { getUserMedia: async () => ({}) as MediaStream } } as unknown as Navigator;
    await requestCamera({ video: true }, granting, state);
    expect(cameraAvailable(withCamera, true, state)).toBe(true);
  });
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
  it("asks to come closer when the face is under a quarter of the picture", () =>
    expect(guide(face(0, { faceFraction: 0.2 }), "front")).toEqual({ good: false, text: t.camCloser }));
  it("asks to come closer when the face is under 400 pixels high", () =>
    expect(guide(face(0, { facePx: 390 }), "front").text).toBe(t.camCloser));
  it("asks to hold still when the frame is soft", () =>
    expect(guide(face(0, { sharpness: 9 }), "front")).toEqual({ good: false, text: t.camSteady }));
  it("tells how to shoot a profile, where the face is often not found", () =>
    expect(guide({ faceCount: 0 }, "right90").text).toBe(t.camProfile));
});

describe("shutterLeads", () => {
  it("makes Şimdi çek lead on a profile the reader cannot see", () => {
    expect(shutterLeads(null, "right90")).toBe(true);
    expect(shutterLeads({ faceCount: 0 }, "left90")).toBe(true);
  });
  it("does not lead on a profile that is read", () => expect(shutterLeads(face(-70), "right90")).toBe(false));
  it("does not lead on the front or 45° views, even without a face", () =>
    expect([shutterLeads(null, "front"), shutterLeads({ faceCount: 0 }, "left45")]).toEqual([false, false]));
});

describe("autoText", () => {
  it("says hold still while a pose is held", () => expect(autoText({ good: true, text: t.camHold }, { kind: "hold", since: 0 })).toBe(t.camHold));
  it("shows the guidance otherwise", () => expect(autoText({ good: false, text: t.camCloser }, { kind: "wait" })).toBe(t.camCloser));
});

describe("cameraKey", () => {
  it("closes the open camera on Esc", () => expect(cameraKey("Escape", { stopped: false, onPage: true })).toBe("close"));
  it("ignores Esc once the camera stopped", () => expect(cameraKey("Escape", { stopped: true, onPage: true })).toBeNull());
  it("ignores Esc after the layer left the page, even with no stream", () =>
    expect(cameraKey("Escape", { stopped: false, onPage: false })).toBeNull());
  it("ignores other keys", () => expect(cameraKey("Enter", { stopped: false, onPage: true })).toBeNull());
});

describe("aimLine", () => {
  it("says the camera is starting before any reading", () => expect(aimLine(null)).toBe(t.camStarting));
  it("shows the last guidance again after Yeniden çek", () => expect(aimLine({ good: false, text: t.camNoFace })).toBe(t.camNoFace));
  it("stays empty after a good reading, as the hold starts over", () => expect(aimLine({ good: true, text: t.camHold })).toBe(""));
});
