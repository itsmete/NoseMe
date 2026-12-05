// The confirm sheet's decisions; the dialog itself (focus, Esc, scrim) is checked by hand in the browser.
import { describe, expect, it } from "vitest";
import { closeMs, confirmed, onScrim } from "./confirm";
import { t } from "./strings";

describe("confirm sheet", () => {
  it("deletes only on Sil", () => expect(confirmed("do")).toBe(true));
  it.each(["cancel", "escape", "scrim"] as const)("keeps the data on %s", (how) => expect(confirmed(how)).toBe(false));
  it("cancels on a click on the scrim itself", () => {
    const scrim = {} as EventTarget;
    expect(onScrim(scrim, scrim)).toBe(true);
  });
  it("does not cancel on a click inside the sheet", () => expect(onScrim({} as EventTarget, {} as EventTarget)).toBe(false));
  it("closes with a 180 ms exit motion, at once under reduced motion", () => {
    expect(closeMs(false)).toBe(180);
    expect(closeMs(true)).toBe(0);
  });
  it("uses the design's words", () => {
    expect([t.deleteDo, t.cancel]).toEqual(["Sil", "Vazgeç"]);
    expect(t.deleteConfirm).toBe("Fotoğraflar, model ve tüm değişiklikler silinecek. Bu geri alınamaz.");
  });
});
