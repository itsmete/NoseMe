// Pure parts of the viewer seam (#19). WebGL itself is checked by hand on /dev/viewer.html.
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { View } from "./types";
import { diffFits, viewCamera } from "./viewer";

const right90: View = {
  id: "right90", label: { tr: "Sağ profil", en: "Right profile" },
  position: [600, 20, 0], target: [0, 20, 0], up: [0, 1, 0],
};

describe("viewCamera", () => {
  it("places the camera on the view's line in meters, 530/470 as far from the target to frame brow to chin (#230)", () => {
    const [x, y, z] = viewCamera(right90, 20, 1.5).position.toArray();
    expect(x).toBeCloseTo(0.6 * 530 / 470, 9); // 0.676596 m
    expect([y, z]).toEqual([0.02, 0]);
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

describe("diffFits", () => {
  it("accepts one move per vertex", () => expect(diffFits(new Float32Array(4), 4)).toBe(true));
  it("refuses moves made for another mesh", () => expect(diffFits(new Float32Array(5), 4)).toBe(false));
});
