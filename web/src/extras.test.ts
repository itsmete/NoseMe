import { describe, expect, it } from "vitest";
import { angleChip, applyCapture, slotAngle, type Extra, extraFromQc, extraQc, extrasApi, extraStatus, newExtraId, setExtrasApi } from "./extras";
import type { Capture, QcReport } from "./types";

describe("the angle chip of an extra", () => {
  it("says Önden at 0°", () => expect(angleChip(0)).toBe("Önden"));
  it("says Önden at 7°", () => expect(angleChip(7)).toBe("Önden"));
  it("says Önden at -7°", () => expect(angleChip(-7)).toBe("Önden"));
  it("says sol just past 7°", () => expect(angleChip(7.6)).toBe("Yaklaşık 8° sol"));
  it("says sağ for a negative yaw", () => expect(angleChip(-41.4)).toBe("Yaklaşık 41° sağ"));
  it("says sol for a positive yaw", () => expect(angleChip(63)).toBe("Yaklaşık 63° sol"));
  it("says Açı ölçülemedi with no yaw", () => expect(angleChip(null)).toBe("Açı ölçülemedi"));
});

describe("the chip of a photo from below", () => {
  it("says Alttan at pitch 25", () => expect(angleChip(0, 25)).toBe("Alttan"));
  it("keeps the yaw chip at pitch 24.9", () => expect(angleChip(0, 24.9)).toBe("Önden"));
  it("says Alttan at yaw 30", () => expect(angleChip(30, 40)).toBe("Alttan"));
  it("keeps the yaw chip at yaw 30.1", () => expect(angleChip(30.1, 40)).toBe("Yaklaşık 30° sol"));
  it("says Alttan for a negative yaw within 30", () => expect(angleChip(-30, 40)).toBe("Alttan"));
  it("keeps the yaw chip with no pitch", () => expect(angleChip(-20, null)).toBe("Yaklaşık 20° sağ"));
  it("shows Alttan in the status line from QC's pitch", () =>
    expect(extraStatus({ state: "done", yaw_deg: 4, pitch_deg: 32 }).text).toBe("Alttan"));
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
  it("takes the yaw of a found face", () => expect(extraFromQc(qc, 0)).toEqual({ code: null, yaw_deg: -30, pitch_deg: null, measured: true }));
  it("puts no face before a near copy", () => expect(extraFromQc(qc, 1)).toEqual({ code: "extra_no_face", yaw_deg: null, pitch_deg: null, measured: true }));
  it("knows nothing without a report", () => expect(extraFromQc(null, 0)).toEqual({ code: null, yaw_deg: null, pitch_deg: null, measured: false }));
  it("keeps an extra QC has no entry for, with no chip and no error (real mode before #249 C)", () =>
    expect(extraStatus({ state: "done", ...extraFromQc({ photos: [], warnings: [] } as never, 0) })).toEqual({ tone: "ok", text: "", unused: false }));
});

describe("extras matched by the server id", () => {
  const ex = (id: string) => ({ id, type: "image/jpeg", bytes: 1, uploaded_at: "" });
  const cap = (ids: string[], qc: QcReport | null = null): Capture =>
    ({ id: "c", created_at: "", inputs: {} as Capture["inputs"], extras: ids.map(ex), qc, ready: false, job_id: null });
  const tile = (key: string, id?: string): Extra => ({ key, id, file: null, state: "checking" });

  it("finds the id of the extra an add created", () => expect(newExtraId(cap(["a", "b"]), ["a"])).toBe("b"));
  it("finds none when every extra is held", () => expect(newExtraId(cap(["a"]), ["a"])).toBe(null));
  it("drops the tile the server removed and keeps the others", () =>
    expect(applyCapture([tile("k0", "a"), tile("k1", "b"), tile("k2")], cap(["b"])).map((x) => x.key)).toEqual(["k1", "k2"]));
  it("maps QC through the server order, not the local order", () => {
    const qc: QcReport = { version: "1.0", ok: true,
      photos: [{ view: "extra", extra_index: 0, face_found: true, yaw_deg: 40 }, { view: "extra", extra_index: 1, face_found: false }],
      warnings: [{ code: "extra_no_face", severity: "warning", view: "extra", extra_index: 1, message: "" }] };
    const c = cap(["b", "a"], qc); // the server holds b first; the screen shows a first
    expect(extraQc(c, "a")).toEqual({ code: "extra_no_face", yaw_deg: null, pitch_deg: null, measured: true });
    const [a, b] = applyCapture([tile("k0", "a"), tile("k1", "b")], c);
    expect([a.code, a.state, b.yaw_deg, b.code]).toEqual(["extra_no_face", "done", 40, null]);
  });
  it("adds and removes one photo per call through the seam", async () => {
    expect(extrasApi()).toBe(null);
    const calls: string[] = [];
    setExtrasApi({ add: async (f) => { calls.push(`add ${f.name}`); return cap(["a"]); },
      remove: async (id) => { calls.push(`remove ${id}`); return cap([]); } });
    const added = await extrasApi()!.add(new File(["x"], "p.jpg"));
    expect(newExtraId(added, [])).toBe("a");
    await extrasApi()!.remove("a");
    expect(calls).toEqual(["add p.jpg", "remove a"]);
  });
});

describe("the angle chip on a slot", () => {
  const qc = (yaw?: number): QcReport => ({ version: "1.0", ok: true, warnings: [],
    photos: [{ view: "right45", face_found: true, yaw_deg: yaw }, { view: "video", face_found: true, yaw_deg: 0 }] });
  it("shows the measured yaw", () => expect(slotAngle(qc(-44), "right45")).toBe("Yaklaşık 44° sağ"));
  it("shows nothing without a yaw", () => expect(slotAngle(qc(), "right45")).toBe(null));
  it("shows nothing on the video", () => expect(slotAngle(qc(0), "video")).toBe(null));
});
