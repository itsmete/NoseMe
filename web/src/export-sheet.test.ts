// The export sheet's "İçinde" list (drafts/compare.html openSheet, #367).
import { describe, expect, it } from "vitest";
import { contents } from "./export-sheet";
import { t } from "./strings";

describe("the export sheet's contents (#367)", () => {
  it("lists the changes file with its count, then each changed tool with its value", () => {
    const lines = [{ name: "Burun sırtı kemeri", verb: "Azalt", value: "−2,0 mm" }, { name: "Burun ucu kalkıklığı", verb: "Kaldır", value: "+5,0°" }];
    expect(contents(lines)).toEqual([["Değişiklik listesi (JSON)", "2 araç değişti"], ["Burun sırtı kemeri", "−2,0 mm"], ["Burun ucu kalkıklığı", "+5,0°"]]);
  });
  it("says only the model comes down when nothing changed", () => {
    expect(contents([])).toEqual([["Değişiklik listesi (JSON)", ""], ["Değişiklik yok. Yalnız model iner.", ""]]);
  });
  it("uses the design's words", () => {
    expect([t.exportSheet.download, t.sheetButton, t.exportSheet.obj, t.exportSheet.noCopy])
      .toEqual(["İndir", "Pafta indir", "OBJ ve doku", "Dosya bu bilgisayara iner. Sunucu bir kopya tutmaz."]);
  });
});
