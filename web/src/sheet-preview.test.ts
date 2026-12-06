// The Pafta page's toolbar (drafts/sheet.html, #367).
import { describe, expect, it } from "vitest";
import { previewState } from "./sheet-preview";
import { t } from "./strings";

describe("the Pafta page (#367)", () => {
  it("says Görünümler çiziliyor with the buttons off while the views are drawn", () => {
    expect(previewState(null)).toEqual({ status: "Görünümler çiziliyor", ready: false });
  });
  it("turns the buttons on once the page is drawn", () => {
    expect(previewState({} as HTMLCanvasElement)).toEqual({ status: "", ready: true });
  });
  it("shows why it could not be drawn and keeps the buttons off", () => {
    expect(previewState(t.unexpectedError)).toEqual({ status: t.unexpectedError, ready: false });
  });
  it("uses the design's words", () => expect(t.sheetPage).toEqual({ back: "Geri dön", rendering: "Görünümler çiziliyor", print: "Yazdır", pdf: "PDF olarak kaydet" }));
});
