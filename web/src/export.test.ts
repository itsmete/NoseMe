import { describe, expect, it } from "vitest";
import { exportRequest, localIso, zipName } from "./export";

describe("localIso", () => {
  it("writes Istanbul time with +03:00, like the example in API.md 3.5", () => {
    // 09:41 UTC is 12:41 in Istanbul.
    expect(localIso(new Date("2026-12-06T09:41:00Z"), 180)).toBe("2026-12-06T12:41:00+03:00");
  });

  it("writes UTC as +00:00", () => {
    expect(localIso(new Date("2026-12-06T09:41:07Z"), 0)).toBe("2026-12-06T09:41:07+00:00");
  });

  it("writes a zone west of UTC with a minus and half hours", () => {
    // 09:41 UTC minus 3:30 is 06:11.
    expect(localIso(new Date("2026-12-06T09:41:00Z"), -210)).toBe("2026-12-06T06:11:00-03:30");
  });

  it("moves to the next day when the offset crosses midnight", () => {
    expect(localIso(new Date("2026-12-05T22:30:00Z"), 180)).toBe("2026-12-06T01:30:00+03:00");
  });
});

describe("exportRequest", () => {
  it("matches the example of API.md 3.5", () => {
    const body = exportRequest("obj", [{ id: "dorsal_hump", value: -2, unit: "mm" }], "2026-12-06T12:41:00+03:00");
    expect(body).toEqual({
      format: "obj",
      changes: {
        version: "1.0", model: "head.glb", tools_version: "1.0", created_at: "2026-12-06T12:41:00+03:00",
        changes: [{ id: "dorsal_hump", value: -2, unit: "mm" }],
      },
    });
  });

  it("sends an empty list when no slider moved", () => {
    expect(exportRequest("glb", [], "2026-12-06T12:41:00+03:00").changes.changes).toEqual([]);
  });

  it("has only the keys the schema allows", () => {
    const body = exportRequest("glb", [], "x");
    expect(Object.keys(body).sort()).toEqual(["changes", "format"]);
    expect(Object.keys(body.changes).sort()).toEqual(["changes", "created_at", "model", "tools_version", "version"]);
  });
});

describe("zipName", () => {
  it("takes the name the API gives", () => {
    expect(zipName('attachment; filename="noseme-20261206-124100.zip"')).toBe("noseme-20261206-124100.zip");
  });

  it("takes a name without quotes", () => {
    expect(zipName("attachment; filename=noseme-20261206-124100.zip")).toBe("noseme-20261206-124100.zip");
  });

  it("falls back when the header is missing", () => {
    expect(zipName(null)).toBe("noseme.zip");
  });

  it("refuses a name that tries to leave the download folder", () => {
    expect(zipName('attachment; filename="../../evil.sh"')).toBe("noseme.zip");
  });
});
