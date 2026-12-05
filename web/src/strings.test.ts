import { describe, expect, it } from "vitest";
import { midSentence, slotText, t } from "./strings";

describe("view names inside a sentence", () => {
  it("lower-cases a view name", () => expect(midSentence("Sağ çapraz")).toBe("sağ çapraz"));
  it("lower-cases a dotted capital I to i", () => expect(midSentence("İleri")).toBe("ileri"));
  it("writes the webcam lead with a lower-case view", () =>
    expect(t.webcamLead(slotText.front.label)).toBe("Kameraya ön açısıyla bakın. Doğru açıda sabit durunca kendiliğinden çeker; kareyi “Kullan” ile alırsınız."));
  it("writes the video frame lead with a lower-case view", () =>
    expect(t.fromVideoLead(slotText.right45.label)).toMatch(/^Videoda sağ çapraz açısına /));
  it("writes the no-frame line with a lower-case view", () =>
    expect(t.noFrame(slotText.left90.label)).toBe("Videoda sol profil açısına uyan net bir kare bulunamadı. Bir fotoğraf seçin."));
});
