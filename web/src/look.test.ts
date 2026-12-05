// The look's settings without WebGL: materials and lights are plain objects in three.js.
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { LOOK, skinMaterial, softenLights } from "./look";

describe("skinMaterial", () => {
  const map = new THREE.Texture();
  map.colorSpace = THREE.SRGBColorSpace;
  // As GLTFLoader gives it, with the export's roughness (#76).
  const old = new THREE.MeshStandardMaterial({ map, metalness: 0, roughness: 0.85 });

  it("keeps the photo texture and its color space", () => {
    const m = skinMaterial(old);
    expect(m.map).toBe(map);
    expect(m.map!.colorSpace).toBe(THREE.SRGBColorSpace);
  });

  it("is never metal, even when the GLB says it is", () => {
    const metal = new THREE.MeshStandardMaterial({ map, metalness: 1 });
    expect(skinMaterial(metal).metalness).toBe(0);
  });

  it("has the skin roughness", () => {
    expect(skinMaterial(old).roughness).toBe(LOOK.roughness);
  });

  it("adds a faint sheen", () => {
    const m = skinMaterial(old);
    expect(m.sheen).toBe(LOOK.sheen);
    expect(m.sheenRoughness).toBe(LOOK.sheenRoughness);
  });

  it("works on a material without a texture", () => {
    expect(skinMaterial(new THREE.MeshBasicMaterial()).map).toBeNull();
  });

  it("keeps a tint the GLB gives", () => {
    const tinted = new THREE.MeshStandardMaterial({ color: 0xff0000 });
    expect(skinMaterial(tinted).color.getHex()).toBe(0xff0000);
  });
});

describe("softenLights", () => {
  it("dims the hemisphere and the key light, also when the key light rides on the camera", () => {
    const scene = new THREE.Scene();
    const hemi = new THREE.HemisphereLight(0xffffff, 0x888888, 1.6);
    const camera = new THREE.PerspectiveCamera();
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    camera.add(key);
    scene.add(hemi, camera);
    softenLights(scene);
    expect(hemi.intensity).toBe(LOOK.hemisphere);
    expect(key.intensity).toBe(LOOK.key);
  });
});
