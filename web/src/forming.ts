// The forming head on the processing screen (MC's draft in #184): a clay face silhouette with a fine scan grid on
// its skin and thin orbit rings around it; it breathes and turns a little, and the grid turns ink from the nose
// out as the job progresses. The mesh is the demo head of GET /api/v1/demo/head.glb (decision 20), never the
// person's. No head there (404, no WebGL): the screen keeps only the title and the bar.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Job } from "./types";

export const DEMO_HEAD = "/api/v1/demo/head.glb";

/**
 * Per vertex, from positions in mm in the head frame (+Y up, the face looks toward +Z):
 * `region` how strong the grid is (face 1, back of the head 0.16, the nose always 1) and
 * `order` the distance from the nose tip over the largest one, the order in which the grid turns ink.
 */
export function formingWeights(mm: ArrayLike<number>): { region: Float32Array; order: Float32Array } {
  const n = mm.length / 3;
  let tip = 0, zLo = Infinity, zHi = -Infinity;
  for (let i = 0; i < n; i++) {
    const z = mm[3 * i + 2]!;
    if (z > mm[3 * tip + 2]!) tip = i;
    zLo = Math.min(zLo, z); zHi = Math.max(zHi, z);
  }
  const order = new Float32Array(n);
  let far = 0;
  for (let i = 0; i < n; i++) {
    order[i] = Math.hypot(mm[3 * i]! - mm[3 * tip]!, mm[3 * i + 1]! - mm[3 * tip + 1]!, mm[3 * i + 2]! - mm[3 * tip + 2]!);
    far = Math.max(far, order[i]!);
  }
  const region = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    order[i] = far > 0 ? order[i]! / far : 0;
    const facing = zHi > zLo ? (2 * (mm[3 * i + 2]! - zLo)) / (zHi - zLo) - 1 : 1; // -1 at the back, 1 at the tip
    region[i] = Math.max(0.16 + 0.84 * smooth(-0.3, 0.6, facing), 1 - smooth(0.08, 0.22, order[i]!));
  }
  return { region, order };
}

/** Frees the geometry, materials and textures under `root`. */
function disposeTree(root: THREE.Object3D) {
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh || o instanceof THREE.Line)) return;
    o.geometry.dispose();
    for (const m of [o.material].flat()) {
      for (const v of Object.values(m)) if (v instanceof THREE.Texture) v.dispose();
      m.dispose();
    }
  });
}

function smooth(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

export interface Forming { setJob(job: Job): void; stop(): void }

/** Starts the forming head in `stage`; resolves to null (and draws nothing) when there is no demo head or no WebGL. */
export async function formingHead(stage: HTMLElement, url = DEMO_HEAD): Promise<Forming | null> {
  let geo: THREE.BufferGeometry | undefined;
  try {
    const gltf = await new GLTFLoader().loadAsync(url);
    gltf.scene.traverse((o) => { if (!geo && o instanceof THREE.Mesh) geo = o.geometry as THREE.BufferGeometry; });
    disposeTree(gltf.scene); // only the positions are kept, copied below; the texture is never needed
  } catch { return null; }
  if (!geo) return null;
  const m = geo.getAttribute("position").array;
  const mm = new Float32Array(m.length);
  for (let i = 0; i < m.length; i++) mm[i] = m[i]! * 1000;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(mm, 3));
  if (geo.index) g.setIndex(geo.index.clone());
  const { region, order } = formingWeights(mm);
  g.setAttribute("aRegion", new THREE.BufferAttribute(region, 1));
  g.setAttribute("aOrder", new THREE.BufferAttribute(order, 1));
  g.computeVertexNormals(); g.computeBoundingBox();
  const box = g.boundingBox!;

  const canvas = document.createElement("canvas");
  let renderer: THREE.WebGLRenderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch { return null; }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.append(canvas);

  // Colors from the tokens: the grid from lav-dark to ink, the clay from lav-dark to panel, the rim lav.
  const css = getComputedStyle(document.documentElement);
  const col = (v: string) => new THREE.Color(css.getPropertyValue(v).trim().slice(0, 7));
  const C = box.getCenter(new THREE.Vector3()).add(new THREE.Vector3(0, 12, -6));
  const U = {
    uTime: { value: 0 }, uProg: { value: 0 }, uLive: { value: 1 }, uScan: { value: 0 }, uC: { value: C },
    uLo: { value: box.min.y }, uHi: { value: box.max.y },
    uLav: { value: col("--lav-dark") }, uInk: { value: col("--ink") }, uPanel: { value: col("--panel") }, uRim: { value: col("--lav") },
  };
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(22, 1, 50, 5000);
  const pivot = new THREE.Group(); pivot.position.copy(C); scene.add(pivot);
  const skin = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: U, transparent: true,
    vertexShader: `attribute float aRegion, aOrder; varying float vR, vO, vRim; varying vec3 vObj, vN;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.); vec3 nn = normalize(normalMatrix * normal);
        vRim = 1. - abs(dot(nn, normalize(-mv.xyz))); vR = aRegion; vO = aOrder; vObj = position; vN = nn; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uTime, uProg, uLive, uScan, uLo, uHi; uniform vec3 uC, uLav, uInk, uPanel, uRim;
      varying float vR, vO, vRim; varying vec3 vObj, vN;
      float grid(float v) { float w = fwidth(v); return 1. - smoothstep(0., w * 1.15, abs(fract(v - .5) - .5)); }
      void main() {
        vec3 p = vObj - uC;
        float line = max(grid(p.y / 5.5), grid(atan(p.x, p.z) / (6.2831853 / 64.)) * smoothstep(.98, .82, abs(p.y) / 120.));
        float wave = .55 + .45 * sin(dot(p, vec3(.026, .05, .018)) - uTime * 1.1);
        float y = (vObj.y - uLo) / (uHi - uLo), scan = exp(-pow((y - uScan) / .028, 2.)) * uLive;
        float locked = smoothstep(vO - .03, vO + .03, uProg * 1.1);
        float strength = vR * mix(.35 + .65 * wave * uLive + .3 * (1. - uLive), 1., locked * .6) + scan * .8 * vR;
        float key = clamp(dot(vN, normalize(vec3(-.75, .45, .45))) * .6 + .45, 0., 1.);
        vec3 base = mix(mix(uLav, uPanel, .45), uPanel, key);
        base = mix(base, uRim, pow(vRim, 2.) * .7);
        float neck = smoothstep(uLo + 16., uLo + 72., vObj.y);
        float aBase = ((.5 + .3 * (1. - key)) * (.55 + .45 * vR) + .3 * pow(vRim, 3.)) * neck;
        float aLine = line * clamp(strength, 0., 1.) * .9 * neck;
        gl_FragColor = vec4(mix(base, mix(uLav, uInk, locked), aLine / max(aLine + aBase * (1. - aLine), 1e-3)), clamp(aBase + aLine, 0., 1.));
      }`,
  }));
  skin.position.copy(C).negate(); pivot.add(skin);

  // Orbit rings: thin circles at different tilts, each with a bright arc running along it.
  const R = Math.max(box.max.x - box.min.x, box.max.z - box.min.z) / 2;
  const ring = (r: number, tilt: [number, number], speed: number, phase: number) => {
    const N = 256, pos = new Float32Array(3 * (N + 1)), u = new Float32Array(N + 1);
    for (let i = 0; i <= N; i++) { const a = (i / N) * Math.PI * 2; pos[3 * i] = Math.cos(a) * r; pos[3 * i + 2] = Math.sin(a) * r; u[i] = i / N; }
    const rg = new THREE.BufferGeometry();
    rg.setAttribute("position", new THREE.BufferAttribute(pos, 3)); rg.setAttribute("aU", new THREE.BufferAttribute(u, 1));
    const mat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
      uniforms: { uT: U.uTime, uA: { value: 0 }, uS: { value: speed }, uP: { value: phase }, uLav: U.uLav, uInk: U.uInk },
      vertexShader: `attribute float aU; varying float vU, vF; void main() { vU = aU; vec4 mv = modelViewMatrix * vec4(position, 1.);
        vec4 c = modelViewMatrix * vec4(0., 0., 0., 1.); vF = clamp((mv.z - c.z) / ${r.toFixed(1)} * .5 + .5, 0., 1.); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `uniform float uT, uA, uS, uP; uniform vec3 uLav, uInk; varying float vU, vF;
        void main() { float h = fract(vU - uT * uS + uP); float arc = smoothstep(0., .3, h) * (1. - smoothstep(.3, .34, h));
          gl_FragColor = vec4(mix(uLav, uInk, arc * .6), uA * (.25 + .75 * vF) * (.35 + .65 * arc)); }` });
    const grp = new THREE.Group(); grp.rotation.set(tilt[0], 0, tilt[1]); grp.add(new THREE.Line(rg, mat)); return { grp, mat };
  };
  const rings = [ring(R * 1.22, [0.18, 0.1], 0.05, 0), ring(R * 1.4, [-0.32, -0.22], -0.035, 0.5), ring(R * 1.08, [1.25, 0.35], 0.07, 0.2)];
  rings[0]!.grp.position.y = 10; rings[1]!.grp.position.y = -6;
  pivot.add(...rings.map((r) => r.grp));

  const size = () => {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    const fit = Math.max((box.max.y - box.min.y) * 1.16, (R * 3.1) / camera.aspect);
    camera.position.set(C.x, C.y + 24, C.z + fit / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))));
    camera.lookAt(C.x, C.y - 6, C.z); camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(size); ro.observe(stage); size();

  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let job: Job | null = null, last = 0, t = 0, live = 1, settle = 0, raf = 0;
  const frame = (now: number) => {
    raf = requestAnimationFrame(frame);
    if (document.hidden || now - last < 1000 / 30) return; // 30 fps cap: the laptop runs the model meanwhile
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const status = job?.status ?? "queued";
    live += ((status === "running" || status === "queued" ? 1 : 0) - live) * Math.min(1, dt * 2.2);
    settle += ((status === "done" ? 1 : 0) - settle) * Math.min(1, dt * 1.6);
    t += dt * (still ? 0 : 0.25 + 0.75 * live);
    U.uTime.value = t; U.uLive.value = still ? 0 : live;
    U.uProg.value += ((status === "done" ? 1.2 : job?.progress ?? 0) - U.uProg.value) * Math.min(1, dt * 2.5);
    U.uScan.value = 1.15 - ((t * 0.2) % 1.3);
    pivot.scale.setScalar(1 + 0.02 * Math.sin(t * 1.1) * live);
    pivot.rotation.set(-0.03 + Math.sin(t * 0.29) * 0.05 * live, -0.42 + Math.sin(t * 0.37) * 0.38 * live + 0.1 * settle, 0);
    rings.forEach((r, i) => {
      r.grp.rotation.y += dt * [0.18, -0.12, 0.1][i]! * (0.3 + 0.7 * live);
      r.mat.uniforms.uA!.value = [0.55, 0.4, 0.3][i]! * (1 - 0.7 * settle) * (status === "failed" ? 0.35 : 1);
    });
    renderer.render(scene, camera);
    stage.classList.add("ready");
  };
  raf = requestAnimationFrame(frame);
  return {
    setJob(j) { job = j; },
    stop() { cancelAnimationFrame(raf); ro.disconnect(); disposeTree(scene); renderer.dispose(); renderer.forceContextLoss(); canvas.remove(); },
  };
}
