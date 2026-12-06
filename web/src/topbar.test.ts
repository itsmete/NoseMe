import { describe, expect, it } from "vitest";
import { backLinks, deleteLink, editorStep, stepStates } from "./topbar";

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

describe("deleteLink (#369 review)", () => {
  it("shows Verilerimi sil while editing and keeps its empty place in compare, so the steps do not slide", () => {
    expect([deleteLink("edit"), deleteLink("compare")]).toEqual(["shown", "slot"]);
  });
});

describe("backLinks (MC, 6 Dec)", () => {
  it("links back to the photos once the model is there", () => {
    expect(backLinks("edit")).toEqual(["photos"]);
    expect(backLinks("compare")).toEqual(["photos"]);
  });
  it("has no link while choosing photos or while the model forms", () => {
    expect(backLinks("photos")).toEqual([]);
    expect(backLinks("model")).toEqual([]);
  });
});
