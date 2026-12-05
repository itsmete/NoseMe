import { describe, expect, it } from "vitest";
import { angleChip, extraFromQc, extraStatus, extrasWired, sendExtras, setSendExtras } from "./extras";
import type { QcReport } from "./types";

describe("the angle chip of an extra", () => {
  it("says Önden at 0°", () => expect(angleChip(0)).toBe("Önden"));
  it("says Önden at 7°", () => expect(angleChip(7)).toBe("Önden"));
  it("says Önden at -7°", () => expect(angleChip(-7)).toBe("Önden"));
  it("says sol just past 7°", () => expect(angleChip(7.6)).toBe("Yaklaşık 8° sol"));
  it("says sağ for a negative yaw", () => expect(angleChip(-41.4)).toBe("Yaklaşık 41° sağ"));
  it("says sol for a positive yaw", () => expect(angleChip(63)).toBe("Yaklaşık 63° sol"));
  it("says Açı ölçülemedi with no yaw", () => expect(angleChip(null)).toBe("Açı ölçülemedi"));
});

describe("the status line of an extra", () => {
  const done = { state: "done" as const };
  it("is red for no face", () =>
    expect(extraStatus({ ...done, code: "extra_no_face" })).toEqual({ tone: "notOk", text: "Yüz bulunamadı", unused: true }));
  it("is a dash, not red, for a near copy", () =>
    expect(extraStatus({ ...done, code: "extra_duplicate", yaw_deg: 10 })).toEqual({ tone: "usable", text: "Neredeyse aynısı var", unused: true }));
  it("says Açı ölçülemedi for angle_unknown", () =>
    expect(extraStatus({ ...done, code: "angle_unknown", yaw_deg: 10 })).toEqual({ tone: "usable", text: "Açı ölçülemedi", unused: false }));
  it("shows the angle when measured", () =>
    expect(extraStatus({ ...done, yaw_deg: -28 })).toEqual({ tone: "ok", text: "Yaklaşık 28° sağ", unused: false }));
  it("says Açı ölçülüyor while checking", () => expect(extraStatus({ state: "checking" }).text).toBe("Açı ölçülüyor"));
  it("shows the upload percent", () => expect(extraStatus({ state: "uploading", progress: 0.4 }).text).toBe("Yükleniyor %40"));
});

describe("an extra read from qc.json", () => {
  const qc: QcReport = {
    version: "1.0", ok: true,
    photos: [{ view: "extra", extra_index: 0, face_found: true, yaw_deg: -30 }, { view: "extra", extra_index: 1, face_found: false }],
    warnings: [
      { code: "extra_duplicate", severity: "warning", view: "extra", extra_index: 1, message: "" },
      { code: "extra_no_face", severity: "warning", view: "extra", extra_index: 1, message: "" },
    ],
  };
  it("takes the yaw of a found face", () => expect(extraFromQc(qc, 0)).toEqual({ code: null, yaw_deg: -30 }));
  it("puts no face before a near copy", () => expect(extraFromQc(qc, 1)).toEqual({ code: "extra_no_face", yaw_deg: null }));
  it("knows nothing without a report", () => expect(extraFromQc(null, 0)).toEqual({ code: null, yaw_deg: null }));
});

describe("the seam for the API", () => {
  it("keeps the area hidden and sends nothing until wired, then hands over the list", () => {
    expect(extrasWired()).toBe(false);
    const seen: number[] = [];
    setSendExtras((list) => seen.push(list.length));
    sendExtras([{ key: "x0", file: null, state: "checking" }]);
    expect(extrasWired()).toBe(true);
    expect(seen).toEqual([1]);
  });
});
