// The deleted state's words (design answer on #723, states.deleted in strings.tr.json).
import { describe, expect, it } from "vitest";
import { t } from "./strings";

describe("the deleted state (#731 c)", () => {
  it("uses the design's words, with one way out: back to home", () => {
    expect(t.deletedState).toEqual({ title: "Verileriniz silindi", text: "Fotoğraflar, model ve tüm değişiklikler bu bilgisayardan silindi.", action: "Yeniden başla" });
  });
});
