import { describe, expect, it } from "vitest";
import type { Capture, Limits, QcWarning, Slot } from "./types";
import { barText, busyIcon, busyLabel, extraUpState, fileMeta, fileSize, finalPlacement, guideStep, helpLimits, limitChips, menuStep, nextStep, placeRows, profileMissing, removeKind, searchSpent, SIL, dome, silhouetteClass, silhouetteMarkup, silYaw, slotActionKinds, slotLook, slotStatus, stepActions, stepDone, stripText, tileEnter, tileKeys, tooBigView, TURN, turnNext, workView } from "./upload-view";

const input = { type: "image/jpeg", bytes: 2_483_021, uploaded_at: "" };
function capture(filled: Slot[], warnings: QcWarning[] = [], ready = true): Capture {
  const inputs = Object.fromEntries((["front", "right45", "left45", "right90", "left90", "video"] as Slot[])
    .map((s) => [s, filled.includes(s) ? input : null])) as Capture["inputs"];
  return { id: "c", created_at: "", inputs, qc: { version: "1.0", ok: true, photos: [], warnings }, ready, job_id: null };
}
const warn = (view: Slot, severity: QcWarning["severity"]): QcWarning => ({ code: "blurry", severity, view, message: "m" });
const three: Slot[] = ["front", "right45", "left45"];

describe("slotLook", () => {
  it("is empty with no upload", () => expect(slotLook(null, "front", false)).toBe("empty"));
  it("is busy while working, filled or not", () => expect(slotLook(capture(three), "front", true)).toBe("busy"));
  it("is ok with no warning", () => expect(slotLook(capture(three), "front", false)).toBe("ok"));
  it("is usable with a warning", () => expect(slotLook(capture(three, [warn("front", "warning")]), "front", false)).toBe("usable"));
  it("is not ok with an error", () => expect(slotLook(capture(three, [warn("front", "error"), warn("front", "warning")]), "front", false)).toBe("notOk"));
  it("stays ok with only a note", () => expect(slotLook(capture(three, [warn("front", "info")]), "front", false)).toBe("ok"));
});

describe("slotStatus", () => {
  it("puts a lost connection first", () => expect(slotStatus({ lost: true, search: {} }, "busy")).toBe("lost"));
  it("shows a frame search next", () => expect(slotStatus({ search: {}, noFrame: "none" }, "ok")).toBe("search"));
  it("shows a search that found no frame", () => expect(slotStatus({ noFrame: "unreadable" }, "busy")).toBe("noFrame"));
  it("names a file over the limits until a choice is made from Yönet", () => expect(slotStatus({ ask: {} }, "empty")).toBe("ask"));
  it("shows the work under way", () => expect(slotStatus({}, "busy")).toBe("busy"));
  it("shows QC's judgement when filled", () => expect(slotStatus({}, "notOk")).toBe("notOk"));
  it("shows nothing when empty", () => expect(slotStatus({}, "empty")).toBeNull());
});

describe("slotActionKinds", () => {
  const fn = () => {};
  it("offers a retry before anything else", () => expect(slotActionKinds({ retry: fn, ask: {}, busy: "x" }, true)).toBe("retry"));
  it("offers the ask's fix next", () => expect(slotActionKinds({ ask: {}, search: {} }, false)).toBe("ask"));
  it("offers only Vazgeç while searching", () => expect(slotActionKinds({ search: {}, busy: "x" }, true)).toBe("search"));
  it("offers nothing while busy", () => expect(slotActionKinds({ busy: "x" }, true)).toBe("none"));
  it("offers nothing while frames are shown", () => expect(slotActionKinds({ frames: {} }, false)).toBe("none"));
  it("offers a pick when empty", () => expect(slotActionKinds({}, false)).toBe("empty"));
  it("offers replace and remove when filled", () => expect(slotActionKinds({}, true)).toBe("filled"));
});

describe("barText", () => {
  it("counts the required photos done out of three", () => expect(barText(capture(["front", "right90"]))).toBe("1/3 zorunlu fotoğraf"));
  it("counts two of three", () => expect(barText(capture(["front", "left45"]))).toBe("2/3 zorunlu fotoğraf"));
  it("shows none of three before the first upload", () => expect(barText(null)).toBe("0/3 zorunlu fotoğraf"));
  it("asks to fix a red photo, optional ones too", () =>
    expect(barText(capture([...three, "left90"], [warn("left90", "error")], false))).toBe("Kırmızı işaretli fotoğrafı değiştirin"));
  it("says ready when nothing blocks", () => expect(barText(capture(three, [warn("front", "warning")]))).toBe("Hazır. Fotoğraflar tamam."));
});

describe("fileMeta", () => {
  it("shows the type and the size with a decimal comma", () => expect(fileMeta(input)).toBe("JPEG · 2,4 MB"));
  it("names a QuickTime video MOV", () => expect(fileMeta({ ...input, type: "video/quicktime", bytes: 31_457_280 })).toBe("MOV · 30 MB"));
  it("shows a photo under 1 MB in KB, not as 0 MB", () => expect(fileMeta({ ...input, bytes: 40_960 })).toBe("JPEG · 40 KB"));
});

describe("fileSize", () => {
  it("rounds to whole KB under 1 MB", () => expect(fileSize(129_024)).toBe("126 KB"));
  it("never shows 0 KB", () => expect(fileSize(100)).toBe("1 KB"));
  it("switches to MB at 1 MB", () => expect(fileSize(1_048_576)).toBe("1 MB"));
  it("keeps one decimal in MB", () => expect(fileSize(1_258_291)).toBe("1,2 MB"));
});

describe("busyIcon", () => {
  it("shows the up arrow while the file goes up", () => expect(busyIcon("Yükleniyor")).toBe("up"));
  it("shows the half disc for other work", () => expect(busyIcon("Küçültülüyor…")).toBe("running"));
});

describe("tooBigView", () => {
  const MB = 1024 * 1024;
  it("offers to shrink a photo over the limit", () => expect(tooBigView({ kind: "photo", bytes: 26 * MB, maxBytes: 20 * MB })).toMatchObject({
    label: "Çok büyük", short: "26 MB. Sınır 20 MB.", head: "Bu fotoğraf 26 MB. Yüklemeden önce küçültelim mi?",
    action: "Küçült ve yükle", note: "20 MB altına iner. Yüz ayrıntısı korunur.", other: "Başka fotoğraf seç" }));
  it("offers to clip a video that is too long", () =>
    expect(tooBigView({ kind: "video", compress: false, bytes: 59 * MB, maxBytes: 100 * MB, seconds: 24.4, maxSec: 15 })).toMatchObject({
      label: "Çok uzun", short: "24 sn. Sınır 15 sn.", head: "Bu video 24 sn. İlk 15 saniyesini kullanalım mı?",
      action: "Kırp ve yükle", note: "Videonun ilk 15 saniyesi kullanılır.", other: "Başka video seç" }));
  it("calls a long video of unknown length too large", () =>
    expect(tooBigView({ kind: "video", compress: false, bytes: 150 * MB, maxBytes: 100 * MB, seconds: 0, maxSec: 15 }).label).toBe("Çok büyük"));
  it("offers to compress a short video that is too large, keeping its length", () =>
    expect(tooBigView({ kind: "video", compress: true, bytes: 140 * MB, maxBytes: 100 * MB, seconds: 9, maxSec: 15 })).toMatchObject({
      label: "Çok büyük", short: "140 MB. Sınır 100 MB.", head: "Bu video 140 MB. Süresini koruyarak sıkıştıralım mı?",
      action: "Sıkıştır ve yükle", note: "Süre korunur, görüntü biraz küçülür." }));
});

describe("limitChips", () => {
  const limits = { photo: { types: ["image/jpeg", "image/png", "image/heic"], max_bytes: 20 * 1024 * 1024 },
    video: { types: ["video/mp4", "video/quicktime"], max_bytes: 100 * 1024 * 1024, max_seconds: 15 } } as unknown as Limits;
  it("lists the photo types, then the size cap as a soft chip", () => expect(limitChips(limits)[0]).toEqual({ title: "Fotoğraf",
    chips: [{ text: "JPEG", soft: false }, { text: "PNG", soft: false }, { text: "HEIC", soft: false }, { text: "Maks 20 MB", soft: true }] }));
  it("names QuickTime MOV and adds the length cap for video", () => expect(limitChips(limits)[1]!.chips.map((c) => c.text))
    .toEqual(["MP4", "MOV", "Maks 100 MB", "Maks 15 sn"]));
});
describe("menuStep", () => {
  it("moves down and wraps to the first item", () => expect([menuStep(0, 3, "ArrowDown"), menuStep(2, 3, "ArrowDown")]).toEqual([1, 0]));
  it("moves up and wraps to the last item", () => expect(menuStep(0, 3, "ArrowUp")).toBe(2));
  it("stays on other keys", () => expect(menuStep(1, 3, "Tab")).toBe(1));
});

describe("searchSpent", () => {
  it("hides the offer after nothing was found", () => {
    expect(searchSpent({ noFrame: "none" })).toBe(true);
    expect(searchSpent({ noFrame: "unreadable" })).toBe(true);
  });
  it("keeps the offer after a cancel or a found frame", () => {
    expect(searchSpent({})).toBe(false);
    expect(searchSpent({ frames: { list: [], pick: 0, best: 0 } } as { noFrame?: unknown })).toBe(false);
  });
});

describe("too-big work and failure (#199)", () => {
  it("names a file the browser could not prepare before any offer", () => expect(slotStatus({ failed: "x", ask: {} }, "empty")).toBe("failed"));
  it("offers another file and Kaldır after a failure", () => expect(slotActionKinds({ failed: "x" }, false)).toBe("failed"));
  it("shows a lost connection before a failure", () => expect(slotStatus({ lost: true, failed: "x" }, "empty")).toBe("lost"));
  it("counts a video's seconds with the keep-open note", () => expect(workView({ mode: "clip", done: 6.7, total: 15 })).toEqual({
    label: "Video kırpılıyor", line: "6 / 15 sn · Bu sekmeyi açık tutun.", share: 6.7 / 15 }));
  it("shows only the word while a photo shrinks", () => expect(workView({ mode: "shrink", done: 0, total: 0 })).toEqual({ label: "Küçültülüyor", line: null, share: 0 }));
  it("never fills the bar past the end", () => expect(workView({ mode: "compress", done: 20, total: 9 }).share).toBe(1));
});

describe("stripText", () => {
  it("invites several photos at rest", () => expect(stripText(false, false)).toBe("Birden çok fotoğrafınız mı var? Hepsini buraya bırakın, yerlerini baş açısına göre önerelim."));
  it("asks to drop while files are dragged over the page", () => expect(stripText(false, true)).toBe("Bırakın, yerlerini biz önerelim"));
  it("says it is reading, even during a drag", () => expect(stripText(true, true)).toBe("Fotoğraflar inceleniyor"));
});

describe("removeKind", () => {
  it("deletes the photo on the server when the slot already has one, so it does not come back", () => expect(removeKind(true)).toBe("server"));
  it("only clears the tile when nothing was uploaded", () => expect(removeKind(false)).toBe("local"));
});

describe("finalPlacement", () => {
  const placed = [{ slot: "front", index: 0 }, { slot: "right45", index: 2 }, { slot: "left45", index: 3 }];
  it("keeps the proposed slots when nothing was changed", () => expect(finalPlacement(placed, ["front", "right45", "left45"])).toEqual(placed));
  it("leaves out a row set to Yüklenmesin", () => expect(finalPlacement(placed, ["front", null, "left45"]).map((p) => p.index)).toEqual([0, 3]));
  it("moves a row to the slot the person picked", () => expect(finalPlacement(placed, ["right90", "right45", "left45"])[0]).toEqual({ slot: "right90", index: 0 }));
  it("gives a slot picked twice to the first row only", () => expect(finalPlacement(placed, ["front", "front", "left45"]).map((p) => p.index)).toEqual([0, 3]));
  it("leaves out a row whose slot was filled meanwhile, so the count matches", () =>
    expect(finalPlacement(placed, ["front", "right45", "left45"], (slot) => slot !== "right45").map((p) => p.index)).toEqual([0, 3]));
});

describe("turnNext", () => {
  it("steps on in its direction", () => expect(turnNext(4, 1)).toEqual([5, 1]));
  it("turns at the last frame and runs back", () => expect(turnNext(TURN.length - 1, 1)).toEqual([TURN.length - 2, -1]));
  it("turns at the first frame too", () => expect(turnNext(0, -1)).toEqual([1, 1]));
});

describe("silhouetteMarkup (design #352)", () => {
  it("draws the CC0 head's traced outline with the draft's dome, under the page's neck fade", () => {
    const m = silhouetteMarkup(0);
    expect(m).toMatch(/^<g mask="url\(#sil-mask\)"><path d="M[\d .LZ-]+Z"\/><ellipse [^>]+\/><\/g>$/);
    expect(dome(0)).toBe('<ellipse cx="175.5909090909091" cy="92" rx="115.8" ry="114"/>');
    expect(Math.max(...[...m.matchAll(/L\d+ (\d+)/g)].map((x) => +x[1]!))).toBeLessThanOrEqual(440);
  });
  it("draws the video tile as the front", () => expect(silhouetteMarkup(null)).toBe(silhouetteMarkup(0)));
  it("takes the nearest traced angle: 0, ±25, ±45, ±65, ±90", () => {
    expect([...SIL.keys()].sort((a, b) => a - b)).toEqual([-90, -65, -45, -25, 0, 25, 45, 65, 90]);
    expect([silYaw(30), silYaw(-50), silYaw(80), silYaw(null)]).toEqual([25, -45, 90, 0]);
    expect(silhouetteMarkup(45)).not.toBe(silhouetteMarkup(-45));
  });
});

describe("silhouetteClass", () => {
  it("breathes while the stills load", () => expect(silhouetteClass(false)).toBe("sil"));
  it("stays still for a filled slot whose photo cannot be shown", () => expect(silhouetteClass(true)).toBe("sil still"));
});

describe("a tile eases in only where it changed (design #319)", () => {
  const empty = tileKeys(undefined, null, {});
  it("stays still on the first render", () => expect(tileEnter(undefined, empty)).toEqual([]));
  it("stays still when nothing changed", () => expect(tileEnter(empty, tileKeys(undefined, null, {}))).toEqual([]));
  it("fades the picture in when a photo arrives, and lifts the text when the status changes", () =>
    expect(tileEnter(empty, tileKeys("blob:a", "ok", {}))).toEqual(["enter-pic", "enter-meta"]));
  it("lifts only the text when QC's judgement changes under the same picture", () =>
    expect(tileEnter(tileKeys("blob:a", "busy", {}), tileKeys("blob:a", "usable", {}))).toEqual(["enter-meta"]));
  it("does not replay while the upload percent redraws the busy tile", () =>
    expect(tileEnter(tileKeys(undefined, "busy", {}), tileKeys(undefined, "busy", {}))).toEqual([]));
  it("lifts the text when an error appears", () =>
    expect(tileEnter(empty, tileKeys(undefined, null, { error: "Desteklenmeyen dosya" }))).toEqual(["enter-meta"]));
});

describe("placement rows: a photo no slot takes becomes an extra (#367, drafts/upload.html DROP)", () => {
  const plan = { placed: [{ slot: "front" as const, index: 0 }], unplaced: [
    { index: 1, reason: "taken" }, { index: 2, reason: "noFace" }, { index: 3, reason: "unsure" }, { index: 4, reason: "duplicate" }, { index: 5, reason: "sharper" }] };
  it("adds every readable photo with no slot as an extra row, even with no face, the rest stay skipped", () => {
    const { rows, skipped } = placeRows(plan, true);
    expect(rows).toEqual([{ slot: "front", index: 0 }, { slot: "extra", index: 1 }, { slot: "extra", index: 2 },
      { slot: "extra", index: 3 }, { slot: "extra", index: 5 }]);
    expect(skipped.map((s) => s.reason)).toEqual(["duplicate"]);
  });
  it("keeps the old rows when extras are not wired", () => {
    const { rows, skipped } = placeRows(plan, false);
    expect(rows).toEqual([{ slot: "front", index: 0 }]);
    expect(skipped).toHaveLength(5);
  });
  it("uploads any number of extras but each slot once", () => {
    const rows = [{ slot: "front", index: 0 }, { slot: "extra", index: 1 }, { slot: "extra", index: 3 }];
    expect(finalPlacement(rows, ["extra", "extra", "front"])).toEqual([{ slot: "extra", index: 0 }, { slot: "extra", index: 1 }, { slot: "front", index: 3 }]);
    expect(finalPlacement(rows, ["front", "front", null])).toEqual([{ slot: "front", index: 0 }]);
  });
});

describe("upload progress (#367, drafts/upload.html)", () => {
  it("says how much went up while uploading", () => {
    expect(busyLabel("Yükleniyor", 0.62)).toBe("Yükleniyor %62");
    expect(busyLabel("Yükleniyor", 1.4)).toBe("Yükleniyor %100");
  });
  it("keeps the word alone with no share yet, and other busy words as they are", () => {
    expect(busyLabel("Yükleniyor", undefined)).toBe("Yükleniyor");
    expect(busyLabel("Küçültülüyor", 0.5)).toBe("Küçültülüyor");
  });
  it("moves an extra from uploading with its share to Açı ölçülüyor once all of it is sent", () => {
    expect(extraUpState(0.3)).toEqual({ state: "uploading", progress: 0.3 });
    expect(extraUpState(1)).toEqual({ state: "checking" });
  });
});

describe("step by step", () => {
  it("counts a photo QC finds ok or usable as in, and keeps a refused or busy one open", () => {
    expect(stepDone("ok")).toBe(true);
    expect(stepDone("usable")).toBe(true);
    expect(stepDone("notOk")).toBe(false);
    expect(stepDone("busy")).toBe(false);
    expect(stepDone("empty")).toBe(false);
  });
  // The five steps: three required, then the two profiles; "d" in, "s" skipped, "." neither.
  const steps = (marks: string) => [...marks].map((m, i) => ({ done: m === "d", required: i < 3, skipped: m === "s" }));
  it("follows the first required photo still missing", () => {
    expect(guideStep(steps("....."), null)).toBe(0);
    expect(guideStep(steps("d.d.."), null)).toBe(1);
    expect(guideStep(steps("dd.d."), null)).toBe(2);
  });
  it("asks for a required photo before any profile, even with profiles in", () => expect(guideStep(steps("d.ddd"), null)).toBe(1));
  it("goes on to the profiles once the three are in", () => {
    expect(guideStep(steps("ddd.."), null)).toBe(3);
    expect(guideStep(steps("dddd."), null)).toBe(4);
  });
  it("names the 90° profile still missing, skipped or not, or both (hub and main-rev1 on #470)", () => {
    expect(profileMissing(steps("ddd.."))).toBe("both");
    expect(profileMissing(steps("dddss"))).toBe("both");
    expect(profileMissing(steps("dddsd"))).toBe("right90");
    expect(profileMissing(steps("dddd."))).toBe("left90");
    expect(profileMissing(steps("ddddd"))).toBe(null);
  });
  it("passes over a skipped profile", () => {
    expect(guideStep(steps("ddds."), null)).toBe(4);
    expect(nextStep(steps("ddds."))).toBe(4);
  });
  it("shows the ready card once the profiles are in or skipped", () => {
    expect(guideStep(steps("ddddd"), null)).toBe(5);
    expect(guideStep(steps("dddss"), null)).toBe(5);
    expect(guideStep(steps("dddsd"), null)).toBe(5);
  });
  it("keeps a step the person picked, even one already in or skipped", () => {
    expect(guideStep(steps("d...."), 0)).toBe(0);
    expect(guideStep(steps("ddddd"), 1)).toBe(1);
    expect(guideStep(steps("dddss"), 3)).toBe(3);
  });
  it("shows the ready card when asked for with only profiles missing", () => expect(guideStep(steps("ddd.."), 5)).toBe(5));
  it("never shows the ready card with a required photo missing, even when asked for", () => expect(guideStep(steps("d.ddd"), 5)).toBe(4));
  it("offers Sonraki once the photo is in, the ways to add it while open or redone", () => {
    expect(stepActions(true, false, false)).toBe("next");
    expect(stepActions(false, false, false)).toBe("add");
    expect(stepActions(true, true, false)).toBe("add");
  });
  it("joins Videodan al and Kare seç only when the video can give this pose a frame", () => {
    expect(stepActions(false, false, true)).toBe("addPair");
    expect(stepActions(true, true, true)).toBe("addPair");
    expect(stepActions(true, false, true)).toBe("next");
  });
  it("writes the photo limits under the help in one line", () =>
    expect(helpLimits({ photo: { types: ["image/jpeg", "image/png", "image/heic"], max_bytes: 20 * 1024 * 1024 },
      video: { types: ["video/mp4"], max_bytes: 100 * 1024 * 1024, max_seconds: 15 } } as unknown as Limits)).toBe("Fotoğraf: JPEG, PNG, HEIC · Maks 20 MB"));
});
