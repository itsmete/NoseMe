// The CC0 demo head's parts, on an invented scene in meters like the GLB (no file, no WebGL).
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { bakeParts, demoHead, pictureCamera, pictureCenter, headPart, heightRange, noseMorphs, noseTip, partKind, partMaterials, retryDue } from "./demo-head";

/** A mesh from vertex positions in meters, with optional morphs (position and normal deltas in meters). */
function mesh(name: string, pts: number[][], morphs: Record<string, { pos: number[][]; nrm?: number[][] }> = {}) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3));
  const keys = Object.keys(morphs);
  if (keys.length) {
    const attr = (k: string, v: number[][]) => Object.assign(new THREE.Float32BufferAttribute(v.flat(), 3), { name: k }); // the dictionary's keys
    geo.morphAttributes.position = keys.map((k) => attr(k, morphs[k]!.pos));
    geo.morphAttributes.normal = keys.map((k) => attr(k, morphs[k]!.nrm ?? morphs[k]!.pos));
  }
  const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial());
  m.name = name;
  m.updateMorphTargets();
  return m;
}

// Meters, as glTF stores them: the skin with a tip at z 0.11 on the midline and a cheek further forward off it.
const skinPts = [[0, -0.12, 0], [0.001, 0.0, 0.11], [0.06, 0.0, 0.13], [0, 0.09, 0.02]];
function scene() {
  const root = new THREE.Group();
  root.add(mesh("Eyebrows", [[0.03, 0.03, 0.09], [-0.03, 0.03, 0.09], [0, 0.03, 0.09]]));
  root.add(mesh("Body", skinPts, { humpDown: { pos: [[0, 0, 0], [0, 0, -0.002], [0, 0, 0], [0, 0, 0]] }, tipUp: { pos: [[0, 0, 0], [0, 0.001, 0], [0, 0, 0], [0, 0, 0]] } }));
  root.add(mesh("Short02", [[0, 0.1, 0], [0.05, 0.13, 0], [-0.05, 0.1, 0]]));
  root.add(mesh("High-poly", [[0.03, 0.03, 0.08], [0.035, 0.03, 0.08], [0.03, 0.035, 0.08]]));
  return root;
}

describe("the CC0 demo head (design #299/#323)", () => {
  it("bakes every mesh into mm with its world matrix", () => {
    const root = scene();
    root.position.set(0, 0.5, 0); // a node offset in meters, as an export may leave it
    const parts = bakeParts(root);
    expect(parts.map((p) => p.name)).toEqual(["Eyebrows", "Body", "Short02", "High-poly"]);
    const pa = parts[1]!.geo.getAttribute("position");
    expect([pa.getX(1), pa.getY(1), pa.getZ(1)].map((v) => Math.round(v * 1000) / 1000)).toEqual([1, 500, 110]);
  });

  it("scales the position morphs to mm but does not move them with the node", () => {
    const root = scene();
    root.position.set(0, 0.5, 0);
    const m = bakeParts(root)[1]!.geo.morphAttributes.position![0]!;
    expect(m.getZ(1)).toBeCloseTo(-2, 6);
    expect(m.getY(1)).toBeCloseTo(0, 6);
  });

  it("keeps the normal morphs as deltas: turned with the node, not scaled to mm, not made unit length", () => {
    const root = scene();
    root.rotation.y = Math.PI / 2; // +Z turns to +X
    const n = bakeParts(root)[1]!.geo.morphAttributes.normal![0]!;
    expect(n.getX(1)).toBeCloseTo(-0.002, 7);
    expect(Math.hypot(n.getX(1), n.getY(1), n.getZ(1))).toBeCloseTo(0.002, 7);
  });

  it("takes the mesh with humpDown as the head, even when the eyebrows come first", () => {
    const parts = bakeParts(scene());
    expect(headPart(parts)!.name).toBe("Body");
  });

  it("calls the head skin, High-poly and eyes eyes, and brows, lashes and hair cards", () => {
    const parts = bakeParts(scene()), head = headPart(parts)!;
    expect(parts.map((p) => partKind(p, head))).toEqual(["card", "skin", "card", "eye"]);
    const named = (name: string) => ({ ...parts[0]!, name });
    expect(["Eyelashes01", "eyebrow010", "Eye_brown"].map((n) => partKind(named(n), head))).toEqual(["card", "card", "eye"]);
  });

  it("finds the tip on the midline, not a cheek further forward", () => {
    const tip = noseTip(headPart(bakeParts(scene()))!.geo);
    expect([tip.x, tip.y, tip.z].map((v) => Math.round(v))).toEqual([1, 0, 110]);
  });

  it("measures the height from the chin to the top of the hair", () => {
    const parts = bakeParts(scene());
    expect(heightRange(parts, headPart(parts)!).map((v) => Math.round(v))).toEqual([-120, 130]);
  });

  it("maps tool values onto the nose morphs by how far each moves the nose", () => {
    const m = noseMorphs({ dorsal_hump: -3.33, tip_rotation: 10, tip_projection: 5.9 });
    expect(m.humpDown).toBeCloseTo(1);
    expect(m.humpUp).toBe(0);
    expect(m.tipUp).toBeCloseTo(0.95);
    expect(m.tipForward).toBeCloseTo(1);
    expect(noseMorphs({ dorsal_hump: 4.47 }).humpUp).toBeCloseTo(1);
  });

  it("never sets a morph below 0", () => {
    expect(Object.values(noseMorphs({ dorsal_hump: 2, tip_rotation: -15, tip_projection: -3 })).every((x) => x >= 0)).toBe(true);
    expect(noseMorphs({})).toEqual({ humpDown: 0, humpUp: 0, tipUp: 0, tipForward: 0 });
  });

  it("uses the design's skin, eye and two-pass card materials", () => {
    const [skin] = partMaterials("skin", null) as THREE.MeshPhysicalMaterial[];
    expect([skin!.roughness, skin!.specularIntensity, skin!.envMapIntensity, skin!.sheen, skin!.sheenRoughness]).toEqual([0.48, 0.62, 0.2, 0.35, 0.5]);
    expect([skin!.side, skin!.shadowSide]).toEqual([THREE.FrontSide, THREE.BackSide]);
    const [eye] = partMaterials("eye", null) as THREE.MeshPhysicalMaterial[];
    expect([eye!.alphaTest, eye!.roughness, eye!.clearcoat]).toEqual([0.5, 0.15, 0.7]);
    const [core, fringe] = partMaterials("card", null) as THREE.MeshStandardMaterial[];
    expect([core!.alphaTest, core!.transparent, core!.depthWrite]).toEqual([0.5, false, true]);
    expect([fringe!.alphaTest, fringe!.transparent, fringe!.depthWrite]).toEqual([0.02, true, false]);
  });

  it("makes copies with their own materials, cards in two passes that cast no shadow", () => {
    const head = demoHead(bakeParts(scene())), a = head.make(), b = head.make();
    expect(a.group.children).toHaveLength(6); // brows 2, skin 1, hair 2, eye 1
    expect(a.materials.some((m) => b.materials.includes(m))).toBe(false);
    const kids = a.group.children as THREE.Mesh[], cards = kids.filter((m) => m.geometry === kids[0]!.geometry);
    expect(cards.map((m) => [m.castShadow, m.renderOrder])).toEqual([[false, 0], [false, 1]]);
    expect(a.head.castShadow).toBe(true);
  });

  it("sets the nose through the morph dictionary and leaves missing morphs alone", () => {
    const copy = demoHead(bakeParts(scene())).make();
    copy.setNose({ dorsal_hump: -3.33, tip_rotation: 5 });
    const D = copy.head.morphTargetDictionary!;
    expect(copy.head.morphTargetInfluences![D.humpDown!]).toBeCloseTo(1);
    expect(copy.head.morphTargetInfluences![D.tipUp!]).toBeCloseTo(0.475);
    expect(D.humpUp).toBeUndefined();
  });
});

describe("the pictures' framing (renderYaws, #354 review)", () => {
  it("looks at the head like the drafts: fov 20, 900 mm in front, 20 mm above the centre, 14 mm below it", () => {
    const tip = new THREE.Vector3(0, 1650, 110), c = pictureCenter(tip), cam = pictureCamera(tip, 360, 440);
    expect([c.x, c.y, c.z]).toEqual([0, 1658, 10]); // 8 mm above the tip, 10 cm behind it
    expect([cam.fov, cam.aspect]).toEqual([20, 360 / 440]);
    expect(cam.position.toArray()).toEqual([0, 1678, 910]);
    const ahead = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.quaternion);
    expect(ahead.y / -ahead.z).toBeCloseTo(-34 / 900, 6); // down toward c.y − 14
  });
  it("puts the point it looks at in the middle of the picture", () => {
    const tip = new THREE.Vector3(0, 1650, 110), cam = pictureCamera(tip, 360, 440), c = pictureCenter(tip);
    const p = new THREE.Vector3(c.x, c.y - 14, c.z).project(cam);
    expect(Math.abs(p.x) + Math.abs(p.y)).toBeLessThan(1e-6);
  });
});

describe("retryDue (DK V): a failed load's cooldown before loadDemoHead tries again", () => {
  it("is not due before any failure (0 means none yet)", () => expect(retryDue(0, 100)).toBe(false));
  it("is not due inside the cooldown, home's hero and its own step pictures a moment apart share the failure", () =>
    expect(retryDue(1000, 1000 + 1200, 5000)).toBe(false));
  it("is due once the cooldown has passed", () => expect(retryDue(1000, 1000 + 5000, 5000)).toBe(true));
  it("is not due the instant it fails", () => expect(retryDue(1000, 1000, 5000)).toBe(false));
});
