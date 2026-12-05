import { describe, expect, it } from "vitest";
import { modelServed } from "../src/analysis/analyze";
import { visionFile } from "./vision-guard";

describe("visionFile", () => {
  it("names the model file", () => expect(visionFile("/vision/face_landmarker.task")).toBe("vision/face_landmarker.task"));
  it("drops the query", () => expect(visionFile("/vision/wasm/vision_wasm_internal.wasm?v=1")).toBe("vision/wasm/vision_wasm_internal.wasm"));
  it("leaves other paths alone", () => expect(visionFile("/api/v1/limits")).toBeNull());
  it("leaves the app page alone", () => expect(visionFile("/")).toBeNull());
  it("leaves a broken escape to Vite", () => expect(visionFile("/vision/%E0%A4%A")).toBeNull());
  it("refuses a path that climbs out", () => expect(visionFile("/vision/../../secret")).toBeNull());
});

describe("modelServed", () => {
  it("takes the model as a binary 200", () => expect(modelServed(200, "application/octet-stream")).toBe(true));
  it("takes a 200 with no type", () => expect(modelServed(200, null)).toBe(true));
  it("refuses the index.html fallback", () => expect(modelServed(200, "text/html")).toBe(false));
  it("refuses a 404", () => expect(modelServed(404, "text/plain; charset=utf-8")).toBe(false));
});
