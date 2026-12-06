import { describe, expect, it } from "vitest";
import type { PhotoSlot } from "./pose";
import { applyMove, frozenFiles, suggestMove } from "./relocate";

const none = () => undefined;

describe("suggestMove", () => {
  it("suggests nothing when unsure or already right", () => {
    expect(suggestMove("front", null, () => false, none)).toBeNull();
    expect(suggestMove("front", "front", () => true, none)).toBeNull();
  });
  it("suggests a move into an empty slot", () => {
    expect(suggestMove("front", "left45", () => false, none)).toEqual({ from: "front", to: "left45", swap: false });
  });
  it("suggests a swap when the target holds a photo that is not clearly right", () => {
    expect(suggestMove("right45", "left45", () => true, () => "right45")).toMatchObject({ swap: true });
  });
  it("suggests no swap when the target's file was lost in a reload", () => {
    expect(suggestMove("right45", "left45", () => true, () => undefined, () => false)).toBeNull();
  });
  it("still suggests a move into an empty slot after a reload", () => {
    expect(suggestMove("front", "left45", () => false, none, () => false)).toMatchObject({ swap: false });
  });
  it("leaves a correct target alone", () => {
    expect(suggestMove("front", "left45", () => true, (slot) => slot)).toBeNull();
  });
});

function fake(files: Partial<Record<PhotoSlot, string>>, failOn?: PhotoSlot) {
  const log: string[] = [];
  const held = new Map(Object.entries(files).map(([s, n]) => [s, new File([n], n)]));
  return {
    log,
    file: (s: PhotoSlot) => held.get(s),
    upload: async (s: PhotoSlot, f: File) => {
      if (s === failOn) throw new Error("upload failed");
      log.push(`put ${s} ${f.name}`);
    },
    remove: async (s: PhotoSlot) => void log.push(`delete ${s}`),
  };
}

describe("applyMove", () => {
  it("writes the target first, then empties the source", async () => {
    const api = fake({ front: "a" });
    await applyMove({ from: "front", to: "left45", swap: false }, api);
    expect(api.log).toEqual(["put left45 a", "delete front"]);
  });
  it("swaps two photos", async () => {
    const api = fake({ right45: "a", left45: "b" });
    await applyMove({ from: "right45", to: "left45", swap: true }, api);
    expect(api.log).toEqual(["put left45 a", "put right45 b"]);
  });
  it("keeps the source when the upload fails", async () => {
    const api = fake({ front: "a" }, "left45");
    await expect(applyMove({ from: "front", to: "left45", swap: false }, api)).rejects.toThrow();
    expect(api.log).toEqual([]);
  });
  it("retries a failed swap with the same two files (DK code check C)", async () => {
    const held = new Map<PhotoSlot, File>([["right45", new File(["a"], "a")], ["left45", new File(["b"], "b")]]);
    const swap = { from: "right45" as const, to: "left45" as const, swap: true };
    const file = frozenFiles(swap, (s) => held.get(s));
    const log: string[] = [];
    let fail = true;
    const slots = { file, remove: async () => {},
      upload: async (s: PhotoSlot, f: File) => {
        if (s === "right45" && fail) throw new Error("offline");
        held.set(s, f); // the first put landed: the target holds the moving file now
        log.push(`put ${s} ${f.name}`);
      } };
    await expect(applyMove(swap, slots)).rejects.toThrow();
    fail = false;
    await applyMove(swap, slots);
    expect(log).toEqual(["put left45 a", "put left45 a", "put right45 b"]);
  });
});
