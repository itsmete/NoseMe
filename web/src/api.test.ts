import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "./api";
import { t } from "./strings";

const reply = (status: number, body: string | null) => vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));
const failure = async (call: Promise<unknown>) => call.then(() => { throw new Error("did not fail"); }, (e: unknown) => e as ApiError);

afterEach(() => vi.unstubAllGlobals());

describe("request", () => {
  it("turns a thrown fetch into a network error with the Turkish text", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const err = await failure(api.limits());
    expect(err).toBeInstanceOf(ApiError);
    expect([err.code, err.message, err.status]).toEqual(["network", t.networkError, 0]);
  });

  it("resolves to undefined on 204 and never reads a body", async () => {
    reply(204, null);
    await expect(api.deleteCapture("q3Zt9hVb2kLmN0pQrS1uVw")).resolves.toBeUndefined();
  });

  it("keeps the code, message, status and params of the API's error body", async () => {
    reply(409, JSON.stringify({ error: { code: "job_active", message: "Bu fotoğraflar için model zaten hazırlanıyor.", params: { job_id: "Hk2s0Pq9VnB7xYtR4wL1aZ" } } }));
    const err = await failure(api.startJob("q3Zt9hVb2kLmN0pQrS1uVw"));
    expect([err.code, err.message, err.status, err.params])
      .toEqual(["job_active", "Bu fotoğraflar için model zaten hazırlanıyor.", 409, { job_id: "Hk2s0Pq9VnB7xYtR4wL1aZ" }]);
  });

  it("answers internal with the Turkish text when the error body is not JSON, like a proxy's 502 page", async () => {
    reply(502, "<html>Bad Gateway</html>");
    const err = await failure(api.getJob("Hk2s0Pq9VnB7xYtR4wL1aZ"));
    expect([err.code, err.message, err.status, err.params]).toEqual(["internal", t.unexpectedError, 502, {}]);
  });

  it("returns the parsed body on success", async () => {
    reply(200, JSON.stringify({ status: "ok" }));
    await expect(api.health()).resolves.toEqual({ status: "ok" });
  });
});

describe("extra photos", () => {
  it("posts one photo as a form to the capture's extras", async () => {
    const f = vi.fn(async () => new Response(JSON.stringify({ id: "c" }), { status: 201 }));
    vi.stubGlobal("fetch", f);
    await expect(api.addExtra("q3Zt9hVb2kLmN0pQrS1uVw", new Blob(["x"]), "a.jpg")).resolves.toEqual({ id: "c" });
    const [path, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect([path, init.method, (init.body as FormData).get("file") instanceof Blob])
      .toEqual(["/api/v1/captures/q3Zt9hVb2kLmN0pQrS1uVw/extras", "POST", true]);
  });
  it("deletes one extra by its id", async () => {
    const f = vi.fn(async () => new Response(JSON.stringify({ id: "c" }), { status: 200 }));
    vi.stubGlobal("fetch", f);
    await api.removeExtra("q3Zt9hVb2kLmN0pQrS1uVw", "Xb7kP2mQ9sLt4VwZ0aRc1d");
    const [path, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect([path, init.method]).toEqual(["/api/v1/captures/q3Zt9hVb2kLmN0pQrS1uVw/extras/Xb7kP2mQ9sLt4VwZ0aRc1d", "DELETE"]);
  });
});
