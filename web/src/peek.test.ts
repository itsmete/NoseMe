import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { endsHold, hold, holdKeyOf, idle, isPeekKey, PEEK_MS, peekAt, peekDisabled, shownValues, TAP_MS } from "./peek";

describe("shownValues", () => {
  const values = { dorsal_hump: -2, tip_rotation: 6 };
  it("is the edit at peek 0, the same object", () => expect(shownValues(values, 0)).toBe(values));
  it("scales every value by 1 − peek", () => expect(shownValues(values, 0.5)).toEqual({ dorsal_hump: -1, tip_rotation: 3 }));
  it("is all zero at peek 1, the original nose", () => expect(Object.values(shownValues(values, 1)).every((v) => v === 0)).toBe(true));
  it("never changes the values it is given", () => {
    shownValues(values, 1);
    expect(values).toEqual({ dorsal_hump: -2, tip_rotation: 6 });
  });
});

describe("peekAt", () => {
  it("starts at from", () => expect(peekAt(0, 1, 0)).toBe(0));
  it("ends at to after 140 ms", () => {
    expect(peekAt(0, 1, PEEK_MS)).toBe(1);
    expect(peekAt(1, 0, PEEK_MS + 50)).toBe(0);
  });
  it("eases out: past halfway at half the time", () => {
    const half = peekAt(0, 1, PEEK_MS / 2);
    expect(half).toBeCloseTo(0.875);
    expect(peekAt(1, 0, PEEK_MS / 2)).toBeCloseTo(0.125);
  });
  it("goes back from where a broken move stood", () => expect(peekAt(0.6, 0, 0)).toBe(0.6));
  it("jumps at once with reduced motion", () => {
    expect(peekAt(0, 1, 0, true)).toBe(1);
    expect(peekAt(1, 0, 0, true)).toBe(0);
  });
});

describe("peekDisabled", () => {
  it("is disabled with no change", () => expect(peekDisabled(0)).toBe(true));
  it("is on with a change", () => expect(peekDisabled(1)).toBe(false));
});

describe("isPeekKey", () => {
  const key = (k: string, extra: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean; repeat: boolean }> = {}) =>
    ({ key: k, ctrlKey: false, metaKey: false, altKey: false, repeat: false, ...extra });
  it("is o on the page", () => expect(isPeekKey(key("o"), "body")).toBe(true));
  it("is O with caps lock or shift", () => expect(isPeekKey(key("O"), "body")).toBe(true));
  it("is o on a slider or a button", () => {
    expect(isPeekKey(key("o"), "input:range")).toBe(true);
    expect(isPeekKey(key("o"), "button")).toBe(true);
  });
  it("is not o in a text input, a text area or an editable element", () => {
    expect(isPeekKey(key("o"), "input:text")).toBe(false);
    expect(isPeekKey(key("o"), "textarea")).toBe(false);
    expect(isPeekKey(key("o"), "editable")).toBe(false);
  });
  it("ignores a held key's repeats", () => expect(isPeekKey(key("o", { repeat: true }), "body")).toBe(false));
  it("is not Ctrl+O, Cmd+O or Alt+O", () => {
    expect(isPeekKey(key("o", { ctrlKey: true }), "body")).toBe(false);
    expect(isPeekKey(key("o", { metaKey: true }), "body")).toBe(false);
    expect(isPeekKey(key("o", { altKey: true }), "body")).toBe(false);
  });
  it("is not another key", () => expect(isPeekKey(key("p"), "body")).toBe(false));
});

describe("hold", () => {
  const down = hold(idle, "press", 1000).hold;
  it("a press holds", () => expect(down).toEqual({ down: true, since: 1000, key: null }));
  it("a press while held changes nothing", () => expect(hold(down, "press", 1200).hold).toBe(down));
  it("a press while disabled does nothing", () => expect(hold(idle, "press", 1000, true).hold.down).toBe(false));
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture", "blur", "keyup", "disabled"] as const) {
    it(`${ev} always ends the hold`, () => expect(hold(down, ev, 5000).hold.down).toBe(false));
  }
  it("a release under 250 ms is a tap and shows the hint", () => expect(hold(down, "pointerup", 1000 + TAP_MS - 1).hint).toBe(true));
  it("a release from 250 ms on is a hold, no hint", () => expect(hold(down, "pointerup", 1000 + TAP_MS).hint).toBe(false));
  it("a quick cancel or blur shows no hint", () => {
    expect(hold(down, "pointercancel", 1100).hint).toBe(false);
    expect(hold(down, "blur", 1100).hint).toBe(false);
  });
  it("losing the change ends the hold without a hint", () => expect(hold(down, "disabled", 1100)).toEqual({ hold: idle, hint: false }));
  it("a second release (pointerup then lostpointercapture) does nothing", () => {
    const up = hold(down, "pointerup", 1100);
    expect(hold(up.hold, "lostpointercapture", 1101)).toEqual({ hold: idle, hint: false });
  });
  it("a blur while held by key then the keyup after focus returns: no stuck state, no second hint", () => {
    const blurred = hold(down, "blur", 3000);
    expect(blurred.hold.down).toBe(false);
    expect(hold(blurred.hold, "keyup", 4000).hint).toBe(false);
  });
  it("the button's blur ends a Space hold when focus leaves with the key down", () => {
    const space = hold(idle, "press", 1000, false, " ").hold;
    expect(hold(space, "blur", 1500)).toEqual({ hold: idle, hint: false });
  });
});

describe("keyboard holds", () => {
  it("names the holding keys", () => {
    expect(holdKeyOf("O")).toBe("o");
    expect(holdKeyOf(" ")).toBe(" ");
    expect(holdKeyOf("Enter")).toBe("Enter");
    expect(holdKeyOf("Tab")).toBe(null);
  });
  it("remembers the key that pressed", () => expect(hold(idle, "press", 0, false, "Enter").hold.key).toBe("Enter"));
  it("the keyup of that key ends the hold, wherever the focus went", () => {
    const space = hold(idle, "press", 0, false, " ").hold;
    expect(endsHold(space, " ")).toBe(true);
    expect(endsHold(hold(idle, "press", 0, false, "o").hold, "O")).toBe(true);
  });
  it("another key's keyup does not", () => {
    const space = hold(idle, "press", 0, false, " ").hold;
    expect(endsHold(space, "Tab")).toBe(false);
    expect(endsHold(space, "o")).toBe(false);
  });
  it("a keyup does not end a pointer hold, nor anything when idle", () => {
    expect(endsHold(hold(idle, "press", 0).hold, " ")).toBe(false);
    expect(endsHold(idle, "o")).toBe(false);
  });
});

describe("overlays while peeking", () => {
  it("hides the region and the measurement lines, as the draft hides every overlay", () => {
    const css = readFileSync(new URL("./style.css", import.meta.url), "utf8");
    const rule = css.split("\n").find((l) => l.startsWith(".viewer.peeking svg.region"));
    expect(rule).toContain(".viewer.peeking svg.lines");
    expect(rule).toContain("opacity: 0");
  });
});
