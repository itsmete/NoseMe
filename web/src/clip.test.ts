import { describe, expect, it } from "vitest";
import { clipBitrate, videoFix, within } from "./media";

describe("clipBitrate", () => {
  it("is capped at 8 Mbit/s when the limit is generous", () => expect(clipBitrate(104_857_600, 15)).toBe(8_000_000));
  it("leaves 15 percent of a small limit free", () => expect(clipBitrate(2_000_000, 10)).toBe(1_360_000));
});

describe("within", () => {
  it("passes the result through", async () => await expect(within(Promise.resolve(7), 1000)).resolves.toBe(7));
  it("rejects work that never answers", async () => await expect(within(new Promise(() => {}), 5)).rejects.toThrow("timeout"));
});

describe("videoFix", () => {
  it("compresses a video within the length limit and keeps all of it", () =>
    expect(videoFix(12, 15)).toEqual({ mode: "compress", seconds: 12.2 }));
  it("compresses a video exactly at the length limit", () => expect(videoFix(15, 15)).toEqual({ mode: "compress", seconds: 15.2 }));
  it("clips a longer video to the limit", () => expect(videoFix(40, 15)).toEqual({ mode: "clip", seconds: 15 }));
  it("clips when the length is unknown", () => expect(videoFix(0, 15)).toEqual({ mode: "clip", seconds: 15 }));
});
