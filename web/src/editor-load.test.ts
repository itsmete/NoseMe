import { describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { loadEditor, type Loaders } from "./editor-load";
import { t } from "./strings";
import type { Job } from "./types";
import type { Head } from "./viewer";

const files = Object.fromEntries(["head.glb", "tools.json", "views.json", "report.json"].map((f) => [f, `/api/v1/jobs/J/files/${f}`]));
const job = (f: Record<string, string> | null = files) => ({ id: "J", status: "done", files: f }) as Job;
const head = { base: new Float64Array(3) } as Head;
const loaders = (over: Partial<Loaders> = {}): Loaders => ({
  head: vi.fn().mockResolvedValue(head),
  json: vi.fn().mockImplementation(async (p: string) => ({ file: p })) as Loaders["json"],
  ...over,
});

describe("loadEditor", () => {
  it("loads the model and both JSON files from the job's file links", async () => {
    const load = loaders();
    const r = await loadEditor(job(), load);
    expect(r).toEqual({ kind: "ok", head, tools: { file: files["tools.json"] }, views: { file: files["views.json"] }, landmarks: null });
    expect(load.head).toHaveBeenCalledWith(files["head.glb"]);
  });

  it("loads landmarks.json too when the job has it", async () => {
    const points = { nasion: { index: 0, position: [0, 0, 0] } };
    const json = vi.fn().mockImplementation(async (p: string) => (p === "/l" ? { points } : {}));
    const r = await loadEditor(job({ ...files, "landmarks.json": "/l" }), loaders({ json: json as Loaders["json"] }));
    expect(r.kind === "ok" && r.landmarks).toEqual({ points });
  });

  it("still opens the editor when landmarks.json fails or is not landmarks", async () => {
    for (const bad of [() => Promise.reject(new Error("x")), async () => ({ nope: 1 })]) {
      const json = vi.fn().mockImplementation(async (p: string) => (p === "/l" ? bad() : {}));
      const r = await loadEditor(job({ ...files, "landmarks.json": "/l" }), loaders({ json: json as Loaders["json"] }));
      expect(r).toMatchObject({ kind: "ok", landmarks: null });
    }
  });

  it("fails with our message, and loads nothing, when the job has no file links", async () => {
    const load = loaders();
    expect(await loadEditor(job(null), load)).toEqual({ kind: "error", message: t.modelLoadFailed });
    expect(load.head).not.toHaveBeenCalled();
  });

  it("fails when one of the three files is missing from the links", async () => {
    const { ["views.json"]: _, ...rest } = files;
    expect(await loadEditor(job(rest), loaders())).toEqual({ kind: "error", message: t.modelLoadFailed });
  });

  it("shows the API's own message when a JSON file answers an error (data deleted)", async () => {
    const gone = new ApiError("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.", 404);
    const r = await loadEditor(job(), loaders({ json: vi.fn().mockRejectedValue(gone) }));
    expect(r).toEqual({ kind: "error", message: gone.message });
  });

  it("prefers the API's message when the GLB fails too (a deleted job fails all three)", async () => {
    const gone = new ApiError("not_found", "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.", 404);
    const r = await loadEditor(job(), loaders({
      head: vi.fn().mockRejectedValue(new Error("404")), json: vi.fn().mockRejectedValue(gone),
    }));
    expect(r).toEqual({ kind: "error", message: gone.message });
  });

  it("shows our message when the GLB cannot be read", async () => {
    const r = await loadEditor(job(), loaders({ head: vi.fn().mockRejectedValue(new Error("bad glb")) }));
    expect(r).toEqual({ kind: "error", message: t.modelLoadFailed });
  });
});
