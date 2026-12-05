import { describe, expect, it } from "vitest";
import { editorStep, stepStates } from "./topbar";

describe("stepStates", () => {
  it("marks the steps before the current one done, and the rest next", () => {
    expect(stepStates("model")).toEqual(["done", "current", "next", "next"]);
  });

  it("has nothing done on the first step and all but one done on the last", () => {
    expect(stepStates("photos")).toEqual(["current", "next", "next", "next"]);
    expect(stepStates("compare")).toEqual(["done", "done", "done", "current"]);
  });
});

describe("editorStep (#367)", () => {
  it("marks Düzenle while editing and Karşılaştır in both compare modes", () => {
    expect([editorStep("single"), editorStep("side"), editorStep("curtain")]).toEqual(["edit", "compare", "compare"]);
  });
});
