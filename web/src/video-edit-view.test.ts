import { describe, expect, it } from "vitest";
import type { Analysis } from "./analysis/analyze";
import { autoPicks, cardNote, drag, firstPart, limitLine, missingLine, mmss, searchTimes, spentSlots, stripTimes, ticked, trimShown, useLabel, rangeParts } from "./video-edit-view";
import { t } from "./strings";

const face = (yaw: number): Analysis =>
  ({ faceCount: 1, angles: { yaw, pitch: 0, roll: 0 }, slot: null, sharpness: 20, brightness: 0.5, faceFraction: 0.5, facePx: 600, centerX: 0.5 });

describe("times", () => {
  it("writes minutes and seconds", () => {
    expect(mmss(7.9)).toBe("0:07");
    expect(mmss(75)).toBe("1:15");
  });
  it("keeps the whole of a short video", () => expect(firstPart(9.5, 15)).toEqual({ a: 0, b: 9.5 }));
  it("keeps the first seconds up to the limit of a long one", () => expect(firstPart(40, 15)).toEqual({ a: 0, b: 15 }));
  it("takes the strip's pictures from the middle of its cells", () => expect(stripTimes(12, 4)).toEqual([1.5, 4.5, 7.5, 10.5]));
  it("spreads the search over the kept part only, never its very ends", () => {
    const ts = searchTimes(10, 20, 4);
    expect(ts).toEqual([12, 14, 16, 18]);
  });
});

describe("dragging on the strip", () => {
  const from = { a: 2, b: 8, t0: 5 };
  it("moves the start, never closer than a second to the end", () => expect(drag("a", 7.8, from, 20, 15)).toEqual({ a: 7, b: 8, now: 7 }));
  it("never lets the start leave the video", () => expect(drag("a", -3, from, 20, 15).a).toBe(0));
  it("keeps the part within the limit when the start is pulled back", () => expect(drag("a", 0, { a: 16, b: 18, t0: 0 }, 30, 15).a).toBe(3));
  it("moves the end and the play head with it", () => expect(drag("b", 12, from, 20, 15)).toEqual({ a: 2, b: 12, now: 12 }));
  it("keeps the part within the limit when the end is pulled on", () => expect(drag("b", 30, from, 30, 15).b).toBe(17));
  it("moves the part whole, stopping at the video's end", () => expect(drag("part", 30, from, 20, 15)).toEqual({ a: 14, b: 20, now: 14 }));
  it("moves only the play head on a press elsewhere", () => expect(drag("seek", 11, from, 20, 15)).toEqual({ a: 2, b: 8, now: 11 }));
});

describe("Bu bölümü yükle", () => {
  it("shows once the strip is cut", () => expect(trimShown(1, 10, 10, true)).toBe(true));
  it("stays hidden while the whole video is kept", () => expect(trimShown(0, 10, 10, true)).toBe(false));
  it("stays hidden where the browser cannot record a part", () => expect(trimShown(1, 10, 10, false)).toBe(false));
  it("says the limit, or that the part is over it", () => {
    expect(limitLine(0, 10, 15)).toEqual({ text: t.videoEdit.limit(15), over: false });
    expect(limitLine(0, 20, 15)).toEqual({ text: t.videoEdit.over(20, 15), over: true });
  });
});

describe("our pick for each pose", () => {
  it("takes the nearest frame to each pose, as the tile's search does", () =>
    expect(autoPicks([face(1), face(-40), face(37), face(-66), face(30)])).toEqual({ front: 0, right45: 1, left45: 2, right90: 3 }));
  it("leaves a pose out when no frame is close enough", () => expect(autoPicks([face(20)]).front).toBeUndefined());
  it("reads no pose from frames without a face", () => expect(autoPicks([null, { faceCount: 0 }])).toEqual({}));
  it("comes ticked only where the slot has no photo; by hand always", () => {
    expect(ticked(false)).toBe(true);
    expect(ticked(true)).toBe(false);
    expect(ticked(true, true)).toBe(true);
  });
});

describe("the lines under the cards", () => {
  it("gives a pick's angle as shown and its time", () => expect(cardNote("right45", { yaw: -39, time: 3.2, hand: false }, false)).toBe("45° · 0:03"));
  it("says a hand pick", () => expect(cardNote("front", { yaw: null, time: 5, hand: true }, false)).toBe(`0:05 · ${t.videoEdit.byHand}`));
  it("says a pose with no frame has a photo anyway", () => expect(cardNote("left90", null, true)).toBe(t.videoEdit.hasPhoto));
  it("says a pose with no frame and no photo", () => expect(cardNote("left90", null, false)).toBe(t.videoEdit.autoNone));
  it("lists the required poses still missing", () =>
    expect(missingLine((s) => s === "front", (s) => s === "left45")).toBe(t.videoEdit.autoMissing("Sağ çapraz")));
  it("says nothing when every required pose is covered", () => expect(missingLine(() => true, () => false)).toBe(""));
  it("counts the ticked frames on the button", () => {
    expect(useLabel(0)).toBe(t.videoEdit.autoUse);
    expect(useLabel(2)).toBe(`${t.videoEdit.autoUse} (2)`);
  });
});

describe("a search in vain", () => {
  it("spends the poses a search of the whole video did not find", () => expect(spentSlots({ front: 0, right45: 2 }, 0, 10, 10)).toEqual(["left45", "right90", "left90"]));
  it("spends nothing after a search of a cut part", () => expect(spentSlots({}, 2, 10, 10)).toEqual([]));
});

describe("rangeParts (main-rev2 on #475)", () => {
  it("rounds both ends and the length alike, so the line never contradicts itself", () => {
    expect(rangeParts(0.4, 5.6)).toEqual(["0:00", "0:06", 6]);
    expect(rangeParts(1.2, 5.4)).toEqual(["0:01", "0:05", 4]);
    expect(rangeParts(0, 65)).toEqual(["0:00", "1:05", 65]);
  });
});
