// The look's settings without WebGL: materials and lights are plain objects in three.js.
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { darkInside, INSIDE, LOOK, skinMaterial, softenLights } from "./look";

describe("darkInside", () => {
  const compile = (m: THREE.Material) => {
    const sh = { fragmentShader: "void main() {\n  #include <dithering_fragment>\n}" } as THREE.WebGLProgramParametersWithUniforms;
    m.onBeforeCompile(sh, {} as THREE.WebGLRenderer);
    return sh.fragmentShader;
  };

  it("draws both sides, so the open mouth does not show the page", () => {
    expect(darkInside(new THREE.MeshStandardMaterial()).side).toBe(THREE.DoubleSide);
  });

  it("paints back faces with the dark inside color after the last color step", () => {
    const src = compile(darkInside(new THREE.MeshStandardMaterial()));
    expect(src).toContain(`if (!gl_FrontFacing) gl_FragColor.rgb = ${INSIDE};`);
    expect(src.indexOf("gl_FrontFacing")).toBeGreaterThan(src.indexOf("#include <dithering_fragment>"));
  });

  it("is part of the skin material", () => {
    const skin = skinMaterial(new THREE.MeshStandardMaterial());
    expect(skin.side).toBe(THREE.DoubleSide);
    expect(compile(skin)).toContain("gl_FrontFacing");
  });
});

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
    expect(m.sheenColor.getHex()).toBe(0xffffff); // the glow takes the skin's colour, so dark nostrils stay dark (#782)
    expect(m.sheenColorMap).toBe(m.map);
  });

  it("works on a material without a texture", () => {
    expect(skinMaterial(new THREE.MeshBasicMaterial()).map).toBeNull();
  });

  it("keeps a tint the GLB gives", () => {
    const tinted = new THREE.MeshStandardMaterial({ color: 0xff0000 });
    expect(skinMaterial(tinted).color.getHex()).toBe(0xff0000);
  });

  it("keeps the skin relief (the GLB's normal map) with the loaded normal scale", () => {
    const normalMap = new THREE.Texture();
    // GLTFLoader sets y to -1 for glTF's normal maps; a fresh (1, 1) would turn the relief inside out.
    const relief = new THREE.MeshStandardMaterial({ map, normalMap, normalScale: new THREE.Vector2(0.8, -0.8) });
    const m = skinMaterial(relief);
    expect(m.normalMap).toBe(normalMap);
    expect(m.normalScale.toArray()).toEqual([0.8, -0.8]);
    expect(m.normalScale).not.toBe(relief.normalScale); // a copy: disposing the old material changes nothing
  });

  it("stays smooth on a head without a normal map", () => {
    expect(skinMaterial(old).normalMap).toBeNull();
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
