// Pure parts of the viewer seam (#19). WebGL itself is checked by hand on /dev/viewer.html.
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { View } from "./types";
import { colorsFit, viewCamera } from "./viewer";

const right90: View = {
  id: "right90", label: { tr: "Sağ profil", en: "Right profile" },
  position: [600, 20, 0], target: [0, 20, 0], up: [0, 1, 0],
};

describe("viewCamera", () => {
  it("places the camera at the view position in meters", () => {
    const cam = viewCamera(right90, 20, 1.5);
    expect(cam.position.toArray()).toEqual([0.6, 0.02, 0]);
  });

  it("looks at the view target", () => {
    const cam = viewCamera(right90, 20, 1.5);
    const dir = cam.getWorldDirection(new THREE.Vector3());
    // From (0.6, 0.02, 0) to (0, 0.02, 0): straight along -X.
    expect(dir.x).toBeCloseTo(-1, 6);
    expect(dir.y).toBeCloseTo(0, 6);
    expect(dir.z).toBeCloseTo(0, 6);
  });

  it("keeps the field of view and takes the asked aspect", () => {
    const cam = viewCamera(right90, 20, 1.5);
    expect(cam.fov).toBe(20);
    expect(cam.aspect).toBe(1.5);
  });
});

describe("colorsFit", () => {
  it("accepts one RGB triple per vertex", () => {
    expect(colorsFit(new Float32Array(12), 4)).toBe(true);
  });

  it("refuses an array with one number too few", () => {
    expect(colorsFit(new Float32Array(11), 4)).toBe(false);
  });

  it("refuses colors made for another mesh", () => {
    expect(colorsFit(new Float32Array(15), 4)).toBe(false);
  });
});
