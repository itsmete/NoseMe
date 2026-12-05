import { describe, expect, it } from "vitest";
import { isHeic, pictureState } from "./heic";

const f = (name: string, type = "") => ({ name, type });

describe("isHeic", () => {
  it("knows HEIC and HEIF by type", () => {
    expect(isHeic(f("a", "image/heic"))).toBe(true);
    expect(isHeic(f("a", "image/heif"))).toBe(true);
    expect(isHeic(f("a", "image/heic-sequence"))).toBe(true);
    expect(isHeic(f("a", "IMAGE/HEIC"))).toBe(true);
  });
  it("falls back to the extension when the browser gives no type", () => {
    expect(isHeic(f("IMG_1.HEIC"))).toBe(true);
    expect(isHeic(f("photo.heif"))).toBe(true);
    expect(isHeic(f("a.b.heic"))).toBe(true);
  });
  it("leaves other photos alone", () => {
    expect(isHeic(f("a.jpg", "image/jpeg"))).toBe(false);
    expect(isHeic(f("a.png"))).toBe(false);
    expect(isHeic(f("heic"))).toBe(false);
    expect(isHeic(f("a.heic.jpg"))).toBe(false);
    expect(isHeic(f("", ""))).toBe(false);
  });
});

describe("pictureState (#811)", () => {
  it("shows the picture once there is a URL", () => expect(pictureState("blob:x", undefined)).toEqual({ kind: "img", url: "blob:x" }));
  it("shows the breathing silhouette while a HEIC decodes, never an <img>", () => expect(pictureState(undefined, "decoding")).toEqual({ kind: "decoding" }));
  it("shows the still silhouette when it could not be decoded", () => expect(pictureState(undefined, "failed")).toEqual({ kind: "failed" }));
  it("shows the plain placeholder with no photo", () => expect(pictureState(undefined, undefined)).toEqual({ kind: "none" }));
});
