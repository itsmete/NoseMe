import { describe, expect, it } from "vitest";
import { ApiError } from "./api";
import { checkFile, fileType } from "./media";
import { warningsFor } from "./qc";
import { extraGoneOutcome, routineFocus } from "./upload";
import type { Capture, Limits, QcReport } from "./types";

/** A minimal stand-in for the one button `routineFocus` ever sees: no DOM harness here (as for `extraCall`). */
function fakeButton(cls: string, attrs: Record<string, string> = {}, actParent?: string): Element {
  return {
    tagName: "BUTTON",
    className: cls,
    getAttribute: (k: string) => attrs[k] ?? null,
    closest: () => (actParent === undefined ? null : { dataset: { act: actParent } }),
  } as unknown as Element;
}

const MB = 1024 * 1024;
const limits: Limits = {
  photo: { max_bytes: 20 * MB, types: ["image/jpeg", "image/png", "image/heic"] },
  video: { max_bytes: 100 * MB, max_seconds: 15, types: ["video/mp4", "video/quicktime"] },
  job_timeout_s: 600,
  poll_ms: 500,
};
const f = (name: string, type: string, size: number) => ({ name, type, size });

describe("fileType", () => {
  it("takes the browser's type when it has one", () => expect(fileType(f("a.bin", "image/png", 1))).toBe("image/png"));
  it("reads HEIC from the extension when the browser gives no type", () =>
    expect(fileType(f("IMG_1.HEIC", "", 1))).toBe("image/heic"));
  it("treats image/heif as HEIC", () => expect(fileType(f("a.heif", "image/heif", 1))).toBe("image/heic"));
});

describe("checkFile", () => {
  it("accepts a photo at the limit", () =>
    expect(checkFile(f("a.jpg", "image/jpeg", 20 * MB), "front", limits, null)).toEqual({ kind: "ok" }));
  it("offers to compress a photo one byte over the limit", () =>
    expect(checkFile(f("a.jpg", "image/jpeg", 20 * MB + 1), "front", limits, null).kind).toBe("photo_too_big"));
  it("follows the limit from the server, not a fixed number", () =>
    expect(checkFile(f("a.jpg", "image/jpeg", 6 * MB), "front", { ...limits, photo: { ...limits.photo, max_bytes: 5 * MB } }, null).kind)
      .toBe("photo_too_big"));
  it("refuses a video in a photo slot", () =>
    expect(checkFile(f("a.mp4", "video/mp4", 1), "front", limits, null).kind).toBe("wrong_type"));
  it("refuses a GIF", () => expect(checkFile(f("a.gif", "image/gif", 1), "left45", limits, null).kind).toBe("wrong_type"));
  it("offers to clip a 20 s video", () =>
    expect(checkFile(f("a.mov", "video/quicktime", 30 * MB), "video", limits, 20)).toEqual({ kind: "video_too_big", seconds: 20 }));
  it("offers to clip a short video that is too big", () =>
    expect(checkFile(f("a.mp4", "video/mp4", 101 * MB), "video", limits, 8).kind).toBe("video_too_big"));
  it("accepts a 15 s video", () => expect(checkFile(f("a.mp4", "video/mp4", 30 * MB), "video", limits, 15).kind).toBe("ok"));
  it("accepts a video of unknown length under the size limit; QC checks the length", () =>
    expect(checkFile(f("a.mp4", "video/mp4", 30 * MB), "video", limits, null).kind).toBe("ok"));
});

describe("warningsFor", () => {
  const qc: QcReport = {
    version: "1.0", ok: false, photos: [],
    warnings: [
      { code: "blurry", severity: "warning", view: "front", message: "b" },
      { code: "missing_photo", severity: "error", view: "right45", message: "m" },
      { code: "wrong_pose", severity: "error", view: "front", message: "p" },
      { code: "video_unusable", severity: "info", message: "v" },
    ],
  };
  it("puts errors before warnings for a slot", () =>
    expect(warningsFor(qc, "front").map((w) => w.code)).toEqual(["wrong_pose", "blurry"]));
  it("never shows missing_photo; the empty slot says it", () => expect(warningsFor(qc, "right45")).toEqual([]));
  it("gives the warnings without a view when slot is null", () =>
    expect(warningsFor(qc, null).map((w) => w.code)).toEqual(["video_unusable"]));
  it("gives nothing before the first upload", () => expect(warningsFor(null, "front")).toEqual([]));
});

describe("routineFocus (DK I): the control to keep after a routine redraw", () => {
  it("keys Değiştir and Kaldır apart, even though both are button.link in the same slot", () => {
    const replace = fakeButton("link", { "data-key": "front:replace" }, "front");
    const remove = fakeButton("link", { "data-key": "front:remove" }, "front");
    expect(routineFocus(replace)).toBe('[data-key="front:replace"]');
    expect(routineFocus(remove)).toBe('[data-key="front:remove"]');
    expect(routineFocus(replace)).not.toBe(routineFocus(remove));
  });
  it("falls back to data-head, data-cam or data-menu when there is no key", () =>
    expect(routineFocus(fakeButton("", { "data-head": "front" }))).toBe('[data-head="front"]'));
  it("without a key or a marker attribute, falls back to its class within its data-act group", () =>
    expect(routineFocus(fakeButton("link", {}, "front"))).toBe('[data-act="front"] button.link'));
  it("gives nothing for a control with no key and no data-act ancestor (Modeli oluştur, before this fix)", () =>
    expect(routineFocus(fakeButton("btn btn-primary"))).toBeNull());
});

describe("extraGoneOutcome (DK E follow-up, #425 review)", () => {
  const capture = { id: "c1" } as Capture;
  it("is gone when the capture itself answers 404 (really deleted)", async () =>
    expect(await extraGoneOutcome("c1", { getCapture: async () => { throw new ApiError("not_found", "x"); } }))
      .toEqual({ kind: "gone" }));
  it("gives the capture back when it still answers 200 (only that extra was already gone)", async () =>
    expect(await extraGoneOutcome("c1", { getCapture: async () => capture })).toEqual({ kind: "capture", capture }));
  it("is unknown on any other failure, so the caller falls back to the usual top line", async () =>
    expect(await extraGoneOutcome("c1", { getCapture: async () => { throw new ApiError("network", "x"); } }))
      .toEqual({ kind: "unknown" }));
});

