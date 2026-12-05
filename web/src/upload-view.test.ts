import { describe, expect, it } from "vitest";
import type { Capture, QcWarning, Slot } from "./types";
import { barText, fileMeta, fileSize, searchSpent, slotActionKinds, slotLook, slotStatus } from "./upload-view";

const input = { type: "image/jpeg", bytes: 2_483_021, uploaded_at: "" };
function capture(filled: Slot[], warnings: QcWarning[] = [], ready = true): Capture {
  const inputs = Object.fromEntries((["front", "right45", "left45", "right90", "left90", "video"] as Slot[])
    .map((s) => [s, filled.includes(s) ? input : null])) as Capture["inputs"];
  return { id: "c", created_at: "", inputs, qc: { version: "1.0", ok: true, photos: [], warnings }, ready, job_id: null };
}
const warn = (view: Slot, severity: QcWarning["severity"]): QcWarning => ({ code: "blurry", severity, view, message: "m" });
const three: Slot[] = ["front", "right45", "left45"];

describe("slotLook", () => {
  it("is empty with no upload", () => expect(slotLook(null, "front", false)).toBe("empty"));
  it("is busy while working, filled or not", () => expect(slotLook(capture(three), "front", true)).toBe("busy"));
  it("is ok with no warning", () => expect(slotLook(capture(three), "front", false)).toBe("ok"));
  it("is usable with a warning", () => expect(slotLook(capture(three, [warn("front", "warning")]), "front", false)).toBe("usable"));
  it("is not ok with an error", () => expect(slotLook(capture(three, [warn("front", "error"), warn("front", "warning")]), "front", false)).toBe("notOk"));
  it("stays ok with only a note", () => expect(slotLook(capture(three, [warn("front", "info")]), "front", false)).toBe("ok"));
});

describe("slotStatus", () => {
  it("puts a lost connection first", () => expect(slotStatus({ lost: true, search: {} }, "busy")).toBe("lost"));
  it("shows a frame search next", () => expect(slotStatus({ search: {}, noFrame: "none" }, "ok")).toBe("search"));
  it("shows a search that found no frame", () => expect(slotStatus({ noFrame: "unreadable" }, "busy")).toBe("noFrame"));
  it("shows the work under way", () => expect(slotStatus({}, "busy")).toBe("busy"));
  it("shows QC's judgement when filled", () => expect(slotStatus({}, "notOk")).toBe("notOk"));
  it("shows nothing when empty", () => expect(slotStatus({}, "empty")).toBeNull());
});

describe("slotActionKinds", () => {
  const fn = () => {};
  it("offers a retry before anything else", () => expect(slotActionKinds({ retry: fn, ask: {}, busy: "x" }, true)).toBe("retry"));
  it("offers the ask's fix next", () => expect(slotActionKinds({ ask: {}, search: {} }, false)).toBe("ask"));
  it("offers only Vazgeç while searching", () => expect(slotActionKinds({ search: {}, busy: "x" }, true)).toBe("search"));
  it("offers nothing while busy", () => expect(slotActionKinds({ busy: "x" }, true)).toBe("none"));
  it("offers nothing while frames are shown", () => expect(slotActionKinds({ frames: {} }, false)).toBe("none"));
  it("offers a pick when empty", () => expect(slotActionKinds({}, false)).toBe("empty"));
  it("offers replace and remove when filled", () => expect(slotActionKinds({}, true)).toBe("filled"));
});

describe("barText", () => {
  it("counts the missing required photos", () => expect(barText(capture(["front", "right90"]))).toBe("2 zorunlu fotoğraf eksik"));
  it("counts all three before the first upload", () => expect(barText(null)).toBe("3 zorunlu fotoğraf eksik"));
  it("asks to fix a red photo, optional ones too", () =>
    expect(barText(capture([...three, "left90"], [warn("left90", "error")], false))).toBe("Kırmızı işaretli fotoğrafı değiştirin"));
  it("says ready when nothing blocks", () => expect(barText(capture(three, [warn("front", "warning")]))).toBe("Hazır. Model yaklaşık 1 dakikada oluşur."));
});

describe("fileMeta", () => {
  it("shows the type and the size with a decimal comma", () => expect(fileMeta(input)).toBe("JPEG · 2,4 MB"));
  it("names a QuickTime video MOV", () => expect(fileMeta({ ...input, type: "video/quicktime", bytes: 31_457_280 })).toBe("MOV · 30 MB"));
  it("shows a photo under 1 MB in KB, not as 0 MB", () => expect(fileMeta({ ...input, bytes: 40_960 })).toBe("JPEG · 40 KB"));
});

describe("fileSize", () => {
  it("rounds to whole KB under 1 MB", () => expect(fileSize(129_024)).toBe("126 KB"));
  it("never shows 0 KB", () => expect(fileSize(100)).toBe("1 KB"));
  it("switches to MB at 1 MB", () => expect(fileSize(1_048_576)).toBe("1 MB"));
  it("keeps one decimal in MB", () => expect(fileSize(1_258_291)).toBe("1,2 MB"));
});

describe("searchSpent", () => {
  it("hides the offer after nothing was found", () => {
    expect(searchSpent({ noFrame: "none" })).toBe(true);
    expect(searchSpent({ noFrame: "unreadable" })).toBe(true);
  });
  it("keeps the offer after a cancel or a found frame", () => {
    expect(searchSpent({})).toBe(false);
    expect(searchSpent({ frames: { list: [], pick: 0, best: 0 } } as { noFrame?: unknown })).toBe(false);
  });
});
