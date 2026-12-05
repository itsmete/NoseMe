// The CC0 demo head (DECISIONS row 27, design #299/#323 head3d.js loadHeroGLB): an invented adult from MakeHuman's
// CC0 assets as one GLB with skin, eyes, brows, lashes and hair cards, from GET /api/v1/demo/head.glb. Every demo
// picture uses it (home hero and steps, upload and capture stills, the forming head); the editor and compare keep
// FLAME. Its nose change is the GLB's own morphs, never applyTools. Loaded once per page; never a user's head.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export const DEMO_GLB = "/api/v1/demo/head.glb";

/** One mesh of the GLB, baked into the head frame in mm (Y up, the face looks to +Z). */
export interface Part { name: string; geo: THREE.BufferGeometry; map: THREE.Texture | null; morphs: Record<string, number> | undefined }
export type PartKind = "skin" | "eye" | "card";

/** Bakes every mesh under `root` into mm: positions by the world matrix x 1000, position morphs by its 3x3, normal
 *  morphs by its normal matrix x 1000 (turned only) and left unnormalized: they are small deltas, and unit length
 *  made the shading patchy. */
export function bakeParts(root: THREE.Object3D): Part[] {
  root.updateMatrixWorld(true);
  const parts: Part[] = [], S = new THREE.Matrix4().makeScale(1000, 1000, 1000);
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    const M = o.matrixWorld.clone().premultiply(S), geo = (o.geometry as THREE.BufferGeometry).clone();
    geo.applyMatrix4(M);
    const L = new THREE.Matrix3().setFromMatrix4(M), R = new THREE.Matrix3().getNormalMatrix(M).multiplyScalar(1000);
    for (const a of geo.morphAttributes.position ?? []) (a as THREE.BufferAttribute).applyMatrix3(L);
    for (const a of geo.morphAttributes.normal ?? []) (a as THREE.BufferAttribute).applyMatrix3(R); // net scale 1: a unit-free delta
    const src = [o.material].flat()[0] as THREE.MeshStandardMaterial | undefined;
    parts.push({ name: o.name, geo, map: src?.map ?? null, morphs: o.morphTargetDictionary });
  });
  return parts;
}

/** The head part carries the nose morphs (humpDown); the first mesh if none does. */
export const headPart = (parts: Part[]) => parts.find((p) => p.morphs?.humpDown !== undefined) ?? parts[0];

/** Skin for the head part; eyes by name (not eyebrows or eyelashes); every other mesh is a card (hair, brows, lashes). */
export function partKind(p: Part, head: Part): PartKind {
  if (p === head) return "skin";
  return /high-poly|eye(?!brow|lash)/i.test(p.name) ? "eye" : "card";
}

/** The nose tip: the head part's most +Z vertex near the midline (|x| < 4 mm). Pages frame on it. */
export function noseTip(geo: THREE.BufferGeometry): THREE.Vector3 {
  const pa = geo.getAttribute("position");
  let tip: THREE.Vector3 | null = null;
  for (let i = 0; i < pa.count; i++) {
    if (Math.abs(pa.getX(i)) < 4 && (!tip || pa.getZ(i) > tip.z)) tip = new THREE.Vector3(pa.getX(i), pa.getY(i), pa.getZ(i));
  }
  if (!tip) throw new Error("demo head: no vertex near the midline");
  return tip;
}

/** The height range in mm: the head part's lowest vertex up to the top of any part (the hair sits above the scalp). */
export function heightRange(parts: Part[], head: Part): [number, number] {
  const pa = head.geo.getAttribute("position");
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < pa.count; i++) { lo = Math.min(lo, pa.getY(i)); hi = Math.max(hi, pa.getY(i)); }
  for (const p of parts) { p.geo.computeBoundingBox(); hi = Math.max(hi, p.geo.boundingBox!.max.y); }
  return [lo, hi];
}

/** Tool values (mm, degrees) to morph influences, by how far each morph moves the nose at 1.0. Never below 0. */
export function noseMorphs(v: { dorsal_hump?: number; tip_rotation?: number; tip_projection?: number }): Record<string, number> {
  const hump = v.dorsal_hump ?? 0, rot = v.tip_rotation ?? 0, proj = v.tip_projection ?? 0, pos = (x: number) => Math.max(0, x);
  return { humpDown: pos(-hump / 3.33), humpUp: pos(hump / 4.47), tipUp: pos(rot * 0.095), tipForward: pos(proj / 5.9) };
}

/** The design's materials. Cards come as two passes: a solid core that writes depth and a blended fringe. */
export function partMaterials(kind: PartKind, map: THREE.Texture | null): THREE.Material[] {
  if (map) map.anisotropy = 8; // strands and pores stay crisp where the surface turns away
  if (kind === "skin") {
    return [new THREE.MeshPhysicalMaterial({ map, roughness: 0.48, specularIntensity: 0.62, envMapIntensity: 0.2,
      sheen: 0.35, sheenColor: new THREE.Color("#e8957f"), sheenRoughness: 0.5, side: THREE.FrontSide, shadowSide: THREE.BackSide })];
  }
  if (kind === "eye") return [new THREE.MeshPhysicalMaterial({ map, alphaTest: 0.5, roughness: 0.15, clearcoat: 0.7, clearcoatRoughness: 0.05, envMapIntensity: 0.5 })];
  const card = { map, roughness: 0.85, side: THREE.DoubleSide, envMapIntensity: 0.2 };
  return [new THREE.MeshStandardMaterial({ ...card, alphaTest: 0.5 }),
    new THREE.MeshStandardMaterial({ ...card, alphaTest: 0.02, transparent: true, depthWrite: false })];
}

/** One copy of the head for one use: shared geometry, its own materials. */
export interface DemoCopy {
  group: THREE.Group;
  /** The skin mesh alone (the forming head draws only this one, in its own look). */
  head: THREE.Mesh;
  materials: THREE.Material[];
  setNose(v: Parameters<typeof noseMorphs>[0]): void;
  dispose(): void;
}
export interface DemoHead { tip: THREE.Vector3; range: [number, number]; make(): DemoCopy }

/** The parsed parts as a head: its tip, its height range, and make() for a copy. */
export function demoHead(parts: Part[]): DemoHead {
  const head = headPart(parts);
  if (!head) throw new Error("demo head: no mesh");
  return { tip: noseTip(head.geo), range: heightRange(parts, head), make() {
    const group = new THREE.Group(), materials: THREE.Material[] = [];
    let skin: THREE.Mesh | null = null;
    for (const p of parts) {
      const kind = partKind(p, head), [core, fringe] = partMaterials(kind, p.map);
      const mesh = new THREE.Mesh(p.geo, core);
      mesh.castShadow = kind !== "card"; // the depth pass ignores the cards' alpha: they would throw solid blocks
      mesh.receiveShadow = true;
      mesh.frustumCulled = false; // the nose may grow past the loaded bounds
      group.add(mesh);
      materials.push(core!);
      if (fringe) { const f = new THREE.Mesh(p.geo, fringe); f.renderOrder = 1; f.receiveShadow = true; f.frustumCulled = false; group.add(f); materials.push(fringe); }
      if (kind === "skin") { skin = mesh; mesh.updateMorphTargets(); }
    }
    const D = head.morphs ?? {};
    return { group, head: skin!, materials,
      setNose(v) {
        const inf = skin!.morphTargetInfluences;
        if (!inf) return;
        for (const [k, x] of Object.entries(noseMorphs(v))) if (D[k] !== undefined) inf[D[k]] = x;
      },
      dispose() { for (const m of materials) m.dispose(); } };
  } };
}

let shared: Promise<DemoHead> | null = null;
/** The demo head, parsed once per page (8.6 MB); every use makes its own copy. A failed load can be tried again. */
export function loadDemoHead(url = DEMO_GLB): Promise<DemoHead> {
  shared ??= new GLTFLoader().loadAsync(url).then((g) => demoHead(bakeParts(g.scene)));
  shared.catch(() => { shared = null; });
  return shared;
}
