import { describe, expect, it } from "vitest";
import { atFullSize, bigEnough, cameraAvailable, largest, lastingRefusal, readScale, requestCamera } from "./webcam";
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

describe("largest", () => {
  const stream = (caps: object | null) => {
    const asked: object[] = [];
    const track = { getCapabilities: caps ? () => caps : undefined, applyConstraints: async (c: object) => { asked.push(c); } };
    return { s: { getVideoTracks: () => [track] } as unknown as MediaStream, asked };
  };
  it("asks the camera for its largest size (TM's phone opened at 478 × 850)", async () => {
    const { s, asked } = stream({ width: { max: 1920 }, height: { max: 1080 } });
    await largest(s);
    expect(asked).toEqual([{ width: { ideal: 1920 }, height: { ideal: 1080 } }]);
  });
  it("leaves the camera as it is when the browser cannot tell its sizes", async () => {
    const { s, asked } = stream(null);
    await largest(s);
    expect(asked).toEqual([]);
  });
  it("keeps going when the camera refuses", async () => {
    const track = { getCapabilities: () => ({ width: { max: 4000 }, height: { max: 3000 } }), applyConstraints: () => Promise.reject(new Error("no")) };
    await expect(largest({ getVideoTracks: () => [track] } as unknown as MediaStream)).resolves.toBeUndefined();
  });
});

describe("a reading from a small copy of the frame", () => {
  it("looks at no more than 1024 px on the longest side", () => {
    expect(readScale(3000, 4000)).toBe(0.256);
    expect(readScale(480, 850)).toBe(1);
  });
  it("judges the face size in the shot's own pixels", () => {
    const small = { faceCount: 1, angles: { yaw: 0, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 128, centerX: 0.5 };
    const full = atFullSize(small, 0.256);
    expect(full).toMatchObject({ facePx: 500, faceFraction: 0.5 });
    expect(bigEnough(full as typeof small)).toBe(true);
  });
  it("leaves a reading without a face as it is", () => {
    expect(atFullSize({ faceCount: 0 }, 0.5)).toEqual({ faceCount: 0 });
    expect(atFullSize(null, 0.5)).toBeNull();
  });
});
