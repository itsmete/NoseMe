import { describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { t } from "./strings";
import { wipeOutcome } from "./wipe";

const id = "q3Zt9hVb2kLmN0pQrS1uVw";
const api = (result: "ok" | Error) => ({ deleteCapture: vi.fn(async () => { if (result !== "ok") throw result; }) });

describe("wipeOutcome", () => {
  it("is deleted when the API answers 204", async () => {
    const a = api("ok");
    expect(await wipeOutcome(id, a)).toEqual({ kind: "deleted" });
    expect(a.deleteCapture).toHaveBeenCalledWith(id);
  });

  it("is deleted when the capture is already gone (404 not_found)", async () => {
    expect(await wipeOutcome(id, api(new ApiError("not_found", "Kayıt bulunamadı.", 404)))).toEqual({ kind: "deleted" });
  });

  it("is an error with the network message when the request fails, so the id is kept", async () => {
    expect(await wipeOutcome(id, api(new ApiError("network", t.networkError)))).toEqual({ kind: "error", message: t.networkError });
  });

  it("is an error with the API's message on a 500", async () => {
    expect(await wipeOutcome(id, api(new ApiError("internal", t.unexpectedError, 500)))).toEqual({ kind: "error", message: t.unexpectedError });
  });

  it("is an error with the Turkish fallback when something else is thrown", async () => {
    expect(await wipeOutcome(id, api(new Error("boom")))).toEqual({ kind: "error", message: t.unexpectedError });
  });
});
