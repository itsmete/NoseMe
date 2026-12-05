// What an extra tile in the İsteğe bağlı grid says (design #331).
import { describe, expect, it } from "vitest";
import { extraLook, extraOrder } from "./extras-view";
import { t } from "./strings";

describe("an extra photo as a slot tile (#331)", () => {
  it("says Uygun beside its name and puts the measured angle on the picture", () => {
    const look = extraLook({ state: "done", measured: true, yaw_deg: -30, pitch_deg: 0, code: null });
    expect(look.status).toBe(t.ok);
    expect(look.chip).toBe(t.extras.right(30));
  });
  it("stays calm with no status while QC has no entry for it (#301)", () => {
    const look = extraLook({ state: "done", measured: false, code: null });
    expect([look.status, look.chip]).toEqual(["", null]);
  });
  it("shows no chip while it is measured", () => {
    const look = extraLook({ state: "checking" });
    expect([look.tone, look.status, look.chip]).toEqual(["busy", t.extras.measuring, null]);
  });
  it("says Yüz bulunamadı in red and that it is not used", () => {
    const look = extraLook({ state: "done", measured: true, face_found: false, code: "extra_no_face" } as never);
    expect([look.tone, look.chip, look.unused]).toEqual(["notOk", null, true]);
  });
  it("calls a near copy unused without red", () => {
    const look = extraLook({ state: "done", measured: true, yaw_deg: 5, code: "extra_duplicate" });
    expect([look.tone, look.status, look.unused]).toEqual(["usable", t.extras.duplicate, true]);
  });
  it("uses the design's words for the grid", () => {
    expect([t.optional, t.suggested, t.extras.add, t.extras.addHint]).toEqual(["İsteğe bağlı", "Hazır poz", "Fotoğraf ekle", "Her açı işe yarar. Birden çok seçebilirsiniz."]);
  });
});

describe("the phone order of the optional grid (#825)", () => {
  it("puts every extra after the video and its picker (0 to 11), and the add tile last", () => {
    expect(extraOrder(0)).toBe(12); // video tile 10, its frame picker 11
    expect([extraOrder(1), extraOrder(2)]).toEqual([13, 14]);
  });
});
