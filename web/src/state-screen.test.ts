// The full-screen states use the design's words and shapes (web/design/drafts/states.html).
import { describe, expect, it } from "vitest";
import design from "../design/strings.tr.json";
import { STATE_LOOK } from "./state-screen";
import { t } from "./strings";

describe("full-screen states", () => {
  it("say what strings.tr.json says, word for word", () => {
    expect(t.states).toEqual(design.states);
  });
  it("offer Verilerimi sil only where something may still be stored", () => {
    expect(Object.entries(STATE_LOOK).filter(([, l]) => l.canDelete).map(([id]) => id).sort()).toEqual(["loadFailed", "offline", "queueFull"]);
  });
  it("draw a failed state as the diamond, the only one in the dark accent", () => {
    expect(Object.entries(STATE_LOOK).filter(([, l]) => l.failed).map(([id, l]) => `${id}:${l.shape}`)).toEqual(["loadFailed:diamond"]);
  });
});
