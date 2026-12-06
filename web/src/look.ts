// Studio look (#114): the photo texture on a skin-like material, soft light from all sides, and a tone curve that
// keeps the photo's colors. The texture already holds the photo's own shading, so the lights stay soft: a strong
// key light would shade the face twice and make it look plastic. Works offline: the room light is generated.
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

export const LOOK = {
  roughness: 0.6, // skin: a soft sheen, no mirror highlights
  sheen: 0.25, // a faint velvet at grazing angles, like fine skin hair
  sheenRoughness: 0.8,
  // White, tinted per pixel by the skin's own texture (sheenColorMap): a fixed pink lit dark nostrils into grey,
  // shiny lumps on real heads (ML orchestrator via main, bus #782); lit skin looks the same.
  sheenColor: 0xffffff,
  // Tuned so a face seen from the front comes out at the texture's own color: on the demo head the front center
  // averages RGB 215,166,138 against 217,169,138 in the texture (the old lights gave 204,158,133).
  envIntensity: 0.4, // the generated room: light from every side
  hemisphere: 0.6, // was 1.6 before the room light
  key: 0.85, // the light that follows the camera; was 1.4
  exposure: 1.0,
};

// The FLAME mouth is an open slit: drawn one-sided, the page shows through it as a pale line. Both sides are
// drawn and the inside is dark, like a closed mouth (MC's design draft, web/design/drafts/head3d.js darkInside).
export const INSIDE = "vec3(.12, .065, .06)";
const CHUNK = "#include <dithering_fragment>";

/** Draws the material on both sides and paints its back faces dark. Returns the same material. */
export function darkInside<M extends THREE.Material>(mat: M): M {
  mat.side = THREE.DoubleSide;
  mat.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace(CHUNK, `${CHUNK}\n  if (!gl_FrontFacing) gl_FragColor.rgb = ${INSIDE};`);
  };
  return mat;
}

/** The skin material: keeps the photo texture (and its color space), never metal, dark inside the mouth. Keeps the
 * skin relief too (the GLB's normal map: pores and fine lines), with the loaded normalScale: GLTFLoader flips its y
 * for glTF, and a fresh (1, 1) would turn the relief inside out. A head without a normal map stays smooth. */
export function skinMaterial(old: THREE.Material): THREE.MeshPhysicalMaterial {
  const std = old as THREE.MeshStandardMaterial;
  const map = std.map ?? null;
  const color = std.color?.clone() ?? new THREE.Color(0xffffff);
  const normalMap = std.normalMap ?? null;
  const normalScale = std.normalScale?.clone() ?? new THREE.Vector2(1, 1);
  return darkInside(new THREE.MeshPhysicalMaterial({
    map, color, metalness: 0, roughness: LOOK.roughness, normalMap, normalScale,
    sheen: LOOK.sheen, sheenRoughness: LOOK.sheenRoughness, sheenColor: new THREE.Color(LOOK.sheenColor), sheenColorMap: map,
  }));
}

/** Sets the lights of the scene to the look: the hemisphere and every directional light (the camera light too). */
export function softenLights(scene: THREE.Object3D) {
  scene.traverse((o) => {
    if (o instanceof THREE.HemisphereLight) o.intensity = LOOK.hemisphere;
    else if (o instanceof THREE.DirectionalLight) o.intensity = LOOK.key;
  });
}

/** Applies the look to a viewer's renderer, scene and head mesh. Returns a function that frees what it made. */
export function applyLook(renderer: THREE.WebGLRenderer, scene: THREE.Scene, mesh: THREE.Mesh): () => void {
  renderer.toneMapping = THREE.NeutralToneMapping; // keeps hues; ACES shifts skin toward orange
  renderer.toneMappingExposure = LOOK.exposure;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const env = pmrem.fromScene(room, 0.04).texture;
  room.dispose();
  pmrem.dispose();
  scene.environment = env;
  scene.environmentIntensity = LOOK.envIntensity;
  const old = [mesh.material].flat()[0];
  mesh.material = skinMaterial(old);
  old.dispose(); // the texture stays: the new material uses it
  softenLights(scene);
  return () => env.dispose();
}
