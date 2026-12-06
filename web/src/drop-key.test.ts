// The same-file key for several photos (DK code check B: plain http on the LAN has no crypto.subtle).
import { describe, expect, it } from "vitest";
import { dropKey } from "./drop-key";

const file = (text: string, name = "a.jpg", lastModified = 1) => Object.assign(new Blob([text]), { name, lastModified });

describe("dropKey", () => {
  it("hashes the bytes where the browser can, so two names of one photo match", async () => {
    expect(await dropKey(file("x", "a.jpg"))).toBe(await dropKey(file("x", "b.jpg")));
    expect(await dropKey(file("x"))).not.toBe(await dropKey(file("y")));
  });
  it("falls back to name, size and date without crypto.subtle", async () => {
    expect(await dropKey(file("xyz", "a.jpg", 7), null)).toBe("a.jpg:3:7");
  });
});
