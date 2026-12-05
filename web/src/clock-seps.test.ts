import { describe, expect, it } from "vitest";
import { splitSeps } from "./dom";

describe("splitSeps", () => {
  it("puts the colon and the comma on their own", () => {
    expect(splitSeps("0:12,1")).toEqual([
      { text: "0", sep: false }, { text: ":", sep: true }, { text: "12", sep: false },
      { text: ",", sep: true }, { text: "1", sep: false },
    ]);
  });
  it("leaves text without separators alone", () => expect(splitSeps("Model 5")).toEqual([{ text: "Model 5", sep: false }]));
});
