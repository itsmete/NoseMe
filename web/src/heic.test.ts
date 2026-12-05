import { describe, expect, it } from "vitest";
import { isHeic, markUnreadable, pictureState } from "./heic";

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

describe("a picture that could not be shown (#361 review)", () => {
  it("drops and frees its URL and stays failed, so no later render tries the broken <img> again", () => {
    const urls = new Map([["front", "blob:a"], ["left45", "blob:b"]]), state = new Map<string, "decoding" | "failed">(), freed: string[] = [];
    markUnreadable(urls, state, "front", (u) => freed.push(u));
    expect(freed).toEqual(["blob:a"]);
    expect(pictureState(urls.get("front"), state.get("front"))).toEqual({ kind: "failed" });
    expect(pictureState(urls.get("left45"), state.get("left45"))).toEqual({ kind: "img", url: "blob:b" }); // the others stay
  });
  it("marks a picture with no URL failed too", () => {
    const urls = new Map<string, string>(), state = new Map<string, "decoding" | "failed">([["x0", "decoding"]]);
    markUnreadable(urls, state, "x0", () => { throw new Error("nothing to free"); });
    expect(state.get("x0")).toBe("failed");
  });
});
