// The light pin for the Pafta and the camera (design #392).
import { describe, expect, it } from "vitest";
import { pinLight } from "./theme";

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
