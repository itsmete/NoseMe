// Ölçümler rows (design #394).
import { describe, expect, it } from "vitest";
import { ROW_IDS, rowInBand, rowValue, rowView } from "./measure-rows";

describe("Ölçümler rows", () => {
  it("lists the panel's measures, then the dorsal line", () => expect(ROW_IDS.at(-1)).toBe("dorsum"));
  it("writes values as the draft does", () => {
    expect(rowValue("nasolabial", 96.6)).toBe("97°");
    expect(rowValue("goode", 0.574)).toBe("0,57");
    expect(rowValue("dorsum", 1.04)).toBe("+1,0 mm");
    expect(rowValue("dorsum", -0.5)).toBe("−0,5 mm");
    expect(rowValue("chin", null)).toBe("–");
  });
  it("says in band by the chosen set", () => {
    expect(rowInBand("nasolabial", 102, "female")).toBe(true);
    expect(rowInBand("nasolabial", 96, "female")).toBe(false);
    expect(rowInBand("dorsum", 0.8, "male")).toBe(true);
    expect(rowInBand("dorsum", 0.8, "female")).toBe(false);
  });
  it("turns to the front for the widths, else to the side", () => expect([rowView("alarIntercanthal"), rowView("goode")]).toEqual(["front", "right90"]));
});
