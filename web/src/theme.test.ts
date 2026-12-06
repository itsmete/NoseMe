// The light pin for the Pafta and the camera (design #392).
import { describe, expect, it } from "vitest";
import { nextTheme, pinLight, savedTheme } from "./theme";

const root = () => ({ dataset: {} as Record<string, string | undefined> }) as unknown as HTMLElement;

describe("pinLight (#392)", () => {
  it("pins light and gives back what was there", () => {
    const r = root();
    r.dataset.theme = "dark";
    const off = pinLight(r);
    expect(r.dataset.theme).toBe("light");
    off();
    expect(r.dataset.theme).toBe("dark");
  });
  it("waits for the last of two pins, and a second call does nothing", () => {
    const r = root();
    const a = pinLight(r), b = pinLight(r);
    a(); a();
    expect(r.dataset.theme).toBe("light");
    b();
    expect(r.dataset.theme).toBeUndefined();
  });
});

describe("the theme switch (#399)", () => {
  it("keeps only light or dark, and storage that throws counts as no choice", () => {
    const store = (v: string | null) => ({ getItem: () => v });
    expect([savedTheme(store("dark")), savedTheme(store("light")), savedTheme(store("auto")), savedTheme(store(null))]).toEqual(["dark", "light", null, null]);
    expect(savedTheme({ getItem: () => { throw new Error("private mode"); } })).toBeNull();
  });
  it("switches to the other theme", () => expect([nextTheme(true), nextTheme(false)]).toEqual(["light", "dark"]));
});
