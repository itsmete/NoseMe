import { describe, expect, it } from "vitest";
import { PATHS, pageOf } from "./router";

describe("pageOf", () => {
  it("names each screen by its own path", () => {
    for (const [page, path] of Object.entries(PATHS)) expect(pageOf(path)).toBe(page);
  });

  it("takes a trailing slash as the same address", () => {
    expect(pageOf("/fotograflar/")).toBe("upload");
    expect(pageOf("")).toBe("home");
  });

  it("knows no other path", () => {
    expect(pageOf("/upload.html")).toBeNull();
    expect(pageOf("/duzenle/x")).toBeNull();
  });
});
