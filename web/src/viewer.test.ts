// Pure parts of the viewer seam (#19). WebGL itself is checked by hand on /dev/viewer.html.
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { View } from "./types";
import { diffFits, framed, viewCamera } from "./viewer";

const right90: View = {
  id: "right90", label: { tr: "Sağ profil", en: "Right profile" },
  position: [600, 20, 0], target: [0, 20, 0], up: [0, 1, 0],
};

describe("viewCamera", () => {
  it("places the camera at the view position in meters (the sheet keeps the views.json cameras)", () => {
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

describe("diffFits", () => {
  it("accepts one move per vertex", () => expect(diffFits(new Float32Array(4), 4)).toBe(true));
  it("refuses moves made for another mesh", () => expect(diffFits(new Float32Array(5), 4)).toBe(false));
});

describe("framed", () => {
  it("puts the screen camera where the fov sees the draft's brow-to-chin height, on the views.json line (#230)", () => {
    // 530 mm · tan 12° / tan 10° = 530 · 0.212557 / 0.176327 = 638.9 mm from the target, along +X here.
    const p = framed(right90, 20);
    expect(p.position[0]).toBeCloseTo(0.6389, 4);
    expect([p.position[1], p.position[2]]).toEqual([0.02, 0]);
    expect(p.target).toEqual([0, 0.02, 0]);
  });
  it("matches the draft itself at its own 24° fov", () => expect(framed(right90, 24).position[0]).toBeCloseTo(0.53, 9));
});
