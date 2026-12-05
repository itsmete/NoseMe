import { afterEach, describe, expect, it } from "vitest";
import { loadEditorModule, resetEditorModule } from "./prefetch";

type Mod = Awaited<ReturnType<typeof loadEditorModule>>;
const fakeModule = {} as Mod;

afterEach(resetEditorModule);

describe("loadEditorModule", () => {
  it("loads the module only once, however often it is asked", async () => {
    let loads = 0;
    const load = () => { loads++; return Promise.resolve(fakeModule); };
    const a = loadEditorModule(load);
    const b = loadEditorModule(load);
    expect(a).toBe(b);
    expect(await a).toBe(fakeModule);
    expect(loads).toBe(1);
  });

  it("tries again after a failed load", async () => {
    let loads = 0;
    const failing = () => { loads++; return Promise.reject(new Error("offline")); };
    await expect(loadEditorModule(failing)).rejects.toThrow("offline");
    await expect(loadEditorModule(() => { loads++; return Promise.resolve(fakeModule); })).resolves.toBe(fakeModule);
    expect(loads).toBe(2);
  });
});
