import { describe, expect, it } from "vitest";
import type { Capture, QcWarning, Slot } from "./types";
import { barText, fileMeta, slotLook } from "./upload-view";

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
});
