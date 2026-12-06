// The forming head on the processing screen (MC's draft in #184): a clay face silhouette with a fine scan grid on
// its skin and strand bundles and particles around it (#273); it breathes and turns a little, and the grid turns ink from the nose
// out as the job progresses. The mesh is the skin of the CC0 demo head (DECISIONS row 27, demo-head.ts) without
// its eyes and hair cards, never the person's. No head there (404, no WebGL): the screen keeps only the title and the bar.
import * as THREE from "three";
import { DEMO_GLB, loadDemoHead } from "./demo-head";
import type { Job } from "./types";

/**
 * How strong the grid is at a point, from its offset in mm to the nose tip (+Y up, the face looks toward +Z). The
 * draft weights it by FLAME's region masks: nose 1, eyes and lips 0.85, forehead 0.62, ears 0.28, scalp 0.16,
 * neck 0.1, the rest 0.5. The demo head has no masks, so the same regions are boxes round the nose tip, measured
 * on the CC0 head. Where boxes overlap, the later mask of the draft wins (the nose over the eyes, the neck over all).
 */
export function regionWeight(dx: number, dy: number, dz: number): number {
  const x = Math.abs(dx);
  if (dy < -88) return 0.1; // neck and shoulders, below the chin
  if (x < 20 && dy > -28 && dy < 40 && dz > -45) return 1; // nose, up to the bridge between the eyes
  if (x < 30 && dy > -62 && dy < -30 && dz > -50) return 0.85; // lips
  if (x > 14 && x < 52 && dy > 12 && dy < 45 && dz > -60) return 0.85; // eyes
  if (x > 64 && dy > -35 && dy < 40 && dz < -110 && dz > -215) return 0.28; // ears
  if (x < 62 && dy > 45 && dy < 125 && dz > -75) return 0.62; // forehead
  if (dy > 45 || dz < -150) return 0.16; // scalp and the back of the head
  return 0.5; // cheeks, jaw, temples
}

/** Averages each value with its mesh neighbours `times` times (the draft does it 12 times), so regions fade into each other. */
export function smoothOver(values: Float32Array, index: ArrayLike<number>, times: number): Float32Array {
  const n = values.length, deg = new Uint32Array(n), faces = index.length - (index.length % 3);
  const edge = (k: number, e: number) => [index[k + e]!, index[k + ((e + 1) % 3)]!] as const;
  for (let k = 0; k < faces; k += 3) for (let e = 0; e < 3; e++) { const [a, b] = edge(k, e); deg[a]!++; deg[b]!++; }
  const start = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) start[i + 1] = start[i]! + deg[i]!;
  const nb = new Uint32Array(start[n]!), at = start.slice(0, n);
  for (let k = 0; k < faces; k += 3) for (let e = 0; e < 3; e++) { const [a, b] = edge(k, e); nb[at[a]!++] = b; nb[at[b]!++] = a; }
  let cur = values;
  for (let t = 0; t < times; t++) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = cur[i]!;
      for (let j = start[i]!; j < start[i + 1]!; j++) s += cur[nb[j]!]!;
      out[i] = s / (deg[i]! + 1);
    }
    cur = out;
  }
  return cur;
}

/**
 * Per vertex, from positions in mm in the head frame (+Y up, the face looks toward +Z) and the triangle index:
 * `region` how strong the grid is (regionWeight, smoothed over the mesh 12 times as in the draft) and
 * `order` the distance from the nose tip over the largest one, the order in which the grid turns ink.
 */
export function formingWeights(mm: ArrayLike<number>, index?: ArrayLike<number>): { region: Float32Array; order: Float32Array } {
  const n = mm.length / 3;
  let tip = 0;
  for (let i = 0; i < n; i++) if (mm[3 * i + 2]! > mm[3 * tip + 2]!) tip = i;
  const [tx, ty, tz] = [mm[3 * tip]!, mm[3 * tip + 1]!, mm[3 * tip + 2]!];
  const order = new Float32Array(n), region = new Float32Array(n);
  let far = 0;
  for (let i = 0; i < n; i++) {
    const dx = mm[3 * i]! - tx, dy = mm[3 * i + 1]! - ty, dz = mm[3 * i + 2]! - tz;
    order[i] = Math.hypot(dx, dy, dz);
    far = Math.max(far, order[i]!);
    region[i] = regionWeight(dx, dy, dz);
  }
  for (let i = 0; i < n; i++) order[i] = far > 0 ? order[i]! / far : 0;
  return { region: index ? smoothOver(region, index, 12) : region, order };
}

/** One strand bundle: radius (× head radius), tilt [x, z], turn (rad/s), arc speed, alpha, phase, line count. */
export type Bundle = [number, [number, number], number, number, number, number, number];
export const BUNDLES: Bundle[] = [
  [1.16, [0.16, 0.08], 0.62, 0.22, 1, 0, 5], [1.32, [-0.3, -0.2], -0.48, 0.17, 0.9, 0.5, 5], [1.08, [1.22, 0.32], 0.74, 0.28, 0.75, 0.2, 5],
  [1.46, [0.42, -0.36], 0.4, 0.15, 0.72, 0.7, 5], [1.24, [-0.9, 0.5], -0.66, 0.25, 0.7, 0.35, 5], [1.56, [0.06, 0.62], 0.34, 0.12, 0.58, 0.9, 4],
  [1.38, [1.5, -0.2], -0.56, 0.2, 0.55, 0.15, 4],
];

/** Line-segment attributes of a bundle: `u` 0..1 round the circle, `k` -1..1 the line's place across the bundle. */
export function strandAttributes(count: number, n = 200): { u: Float32Array; k: Float32Array } {
  const u = new Float32Array(count * n * 2), k = new Float32Array(count * n * 2);
  let j = 0;
  for (let s = 0; s < count; s++) for (let i = 0; i < n; i++) for (const e of [i, i + 1]) {
    u[j] = e / n; k[j++] = count > 1 ? (s / (count - 1)) * 2 - 1 : 0;
  }
  return { u, k };
}

/** Where a strand point sits (bundle frame, mm) at time `t`; the vertex shader does the same. `live` 0 is the still swell. */
export function strandPoint(u: number, k: number, r: number, t: number, live: number, phase: number): [number, number, number] {
  const a = u * Math.PI * 2, amp = 0.35 + 0.65 * live;
  const rr = r * (1 + amp * (0.022 * Math.sin(3 * a + t * 0.8 + phase * 6) + 0.012 * Math.sin(2 * a - t * 0.6 + k * 1.3))) + k * 2.2;
  const y = amp * r * 0.035 * Math.sin(2 * a - t * 0.7 + phase * 4 + k * 0.5);
  return [Math.cos(a) * rr, y, Math.sin(a) * rr];
}

/** Random seeds of `n` particles round a head of radius `r`: angle, shell radius, height, speed, size, phase. */
export function moteSeeds(n: number, r: number, rand: () => number): Record<"aA" | "aR" | "aY" | "aS" | "aZ" | "aP", Float32Array> {
  const out = { aA: new Float32Array(n), aR: new Float32Array(n), aY: new Float32Array(n), aS: new Float32Array(n), aZ: new Float32Array(n), aP: new Float32Array(n) };
  for (let i = 0; i < n; i++) {
    out.aA[i] = rand() * 6.283; out.aR[i] = 1.05 + rand() * 0.6; out.aY[i] = (rand() * 2 - 1) * r * 0.95;
    out.aS[i] = 0.35 + rand() * 0.9; out.aZ[i] = 1.8 + rand() * 3; out.aP[i] = rand();
  }
  return out;
}

/** Frees the geometry, materials and textures under `root`. */
function disposeTree(root: THREE.Object3D) {
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh || o instanceof THREE.Line || o instanceof THREE.Points)) return;
    o.geometry.dispose();
    for (const m of [o.material].flat()) {
      for (const v of Object.values(m)) if (v instanceof THREE.Texture) v.dispose();
      m.dispose();
    }
  });
}

/** A shared uniform: one time or "live" value read by every strand and dot. */
type Num = { value: number };
export interface Strand { grp: THREE.Group; mat: THREE.ShaderMaterial; spin: number; alpha: number }

/**
 * Strand bundles and particles round a head of radius `R` (MC's draft in #273), for the forming head and the home
 * head's loading (MC, 6 Dec: "yükleniyordakine benzeyebilir"). Each bundle is a few thin lines close together whose
 * radius and height swell slowly with angle and time (strandPoint, here in the shader); a bright arc runs along each.
 * The dots sit on a loose shell, swept round with the strands; each drifts up and down and twinkles. `lav` and `ink`
 * are the two line colours (the caller may change them, e.g. with the theme).
 */
export function strandsAndMotes(R: number, uTime: Num, uLive: Num, opts: { bundles?: Bundle[]; motes?: number;
  lav?: THREE.Color; ink?: THREE.Color } = {}): { rings: Strand[]; motes: THREE.Points; uLav: { value: THREE.Color }; uInk: { value: THREE.Color } } {
  const uLav = { value: opts.lav ?? new THREE.Color(0.3, 0.36, 0.52) }, uInk = { value: opts.ink ?? new THREE.Color(0.11, 0.11, 0.12) };
  const bundle = ([r, tilt, spin, run, alpha, phase, count]: Bundle): Strand => {
    const { u, k } = strandAttributes(count, 200);
    const bg = new THREE.BufferGeometry();
    bg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * u.length), 3));
    bg.setAttribute("aU", new THREE.BufferAttribute(u, 1)); bg.setAttribute("aK", new THREE.BufferAttribute(k, 1));
    const mat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
      uniforms: { uT: uTime, uL: uLive, uA: { value: 0 }, uS: { value: run }, uP: { value: phase }, uR: { value: r * R }, uLav, uInk },
      vertexShader: `attribute float aU, aK; uniform float uT, uL, uP, uR; varying float vU, vF, vK;
        void main() { float a = aU * 6.2831853, w = uT, amp = .35 + .65 * uL;
          float rr = uR * (1. + amp * (.022 * sin(3. * a + w * .8 + uP * 6.) + .012 * sin(2. * a - w * .6 + aK * 1.3))) + aK * 2.2;
          float yy = amp * uR * .035 * sin(2. * a - w * .7 + uP * 4. + aK * .5);
          vec4 mv = modelViewMatrix * vec4(cos(a) * rr, yy, sin(a) * rr, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
          vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vU = aU; vK = aK; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `uniform float uT, uA, uS, uP; uniform vec3 uLav, uInk; varying float vU, vF, vK;
        void main() { float h = fract(vU - uT * uS + uP + vK * .025), arc = smoothstep(.0, .28, h) * (1. - smoothstep(.28, .32, h));
          gl_FragColor = vec4(mix(uLav, uInk, arc * .75), min(1., uA * (.35 + .65 * vF) * (.55 + .45 * arc) * (1. - .35 * abs(vK)))); }` });
    const grp = new THREE.Group(); grp.rotation.set(tilt[0], 0, tilt[1]); grp.add(new THREE.LineSegments(bg, mat));
    return { grp, mat, spin, alpha };
  };
  const rings = (opts.bundles ?? BUNDLES).map(bundle);
  [10, -6, 0, 4].forEach((y, i) => { if (rings[i]) rings[i]!.grp.position.y = y; });
  const n = opts.motes ?? 520, seeds = moteSeeds(n, R, Math.random);
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n), 3));
  for (const [name, arr] of Object.entries(seeds)) pg.setAttribute(name, new THREE.BufferAttribute(arr, 1));
  const motes = new THREE.Points(pg, new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
    uniforms: { uT: uTime, uL: uLive, uA: { value: 1 }, uR: { value: R }, uPx: { value: Math.min(devicePixelRatio, 2) }, uLav, uInk },
    vertexShader: `attribute float aA, aR, aY, aS, aZ, aP; uniform float uT, uL, uR, uPx; varying float vF, vTw;
      void main() { float a = aA + uT * aS * .8, r = uR * aR * (1. + .02 * sin(a * 3. + uT * .9 + aP * 6.3));
        float y = aY + 3.5 * sin(uT * .8 + aP * 6.3) * (.4 + .6 * uL);
        vec4 mv = modelViewMatrix * vec4(cos(a) * r, y, sin(a) * r, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
        vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vTw = .45 + .55 * sin(uT * 3.3 + aP * 40.);
        gl_PointSize = aZ * uPx * (.7 + .5 * vF); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uA; uniform vec3 uLav, uInk; varying float vF, vTw;
      void main() { float d = length(gl_PointCoord - .5); if (d > .5) discard;
        gl_FragColor = vec4(mix(uLav, uInk, .35 * vF), uA * (1. - smoothstep(.3, .5, d)) * (.4 + .6 * vF) * vTw); }` }));
  motes.rotation.set(0.12, 0, 0.06);
  return { rings, motes, uLav, uInk };
}

export interface Forming { setJob(job: Job): void; stop(): void }

/** Starts the forming head in `stage`; resolves to null (and draws nothing) when there is no demo head or no WebGL. */
export async function formingHead(stage: HTMLElement, url = DEMO_GLB): Promise<Forming | null> {
  let geo: THREE.BufferGeometry;
  try { geo = (await loadDemoHead(url)).skin; } catch { return null; }
  const mm = Float32Array.from(geo.getAttribute("position").array); // already mm; a copy, the shared head stays as it is
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(mm, 3));
  if (geo.index) g.setIndex(geo.index.clone());
  const { region, order } = formingWeights(mm, geo.index?.array);
  g.setAttribute("aRegion", new THREE.BufferAttribute(region, 1));
  g.setAttribute("aOrder", new THREE.BufferAttribute(order, 1));
  g.computeVertexNormals(); g.computeBoundingBox();
  const box = g.boundingBox!;

  const canvas = document.createElement("canvas");
  let renderer: THREE.WebGLRenderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch { return null; }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.append(canvas);

  // The grid from lav-dark to ink (tokens). The clay is the draft's neutral grey with a cool rim, in the shader below.
  const css = getComputedStyle(document.documentElement);
  const col = (v: string) => new THREE.Color(css.getPropertyValue(v).trim().slice(0, 7));
  const C = box.getCenter(new THREE.Vector3()).add(new THREE.Vector3(0, 12, -6));
  const U = {
    uTime: { value: 0 }, uProg: { value: 0 }, uLive: { value: 1 }, uScan: { value: 0 }, uC: { value: C },
    uLo: { value: box.min.y }, uHi: { value: box.max.y },
    uLav: { value: col("--lav-dark") }, uInk: { value: col("--ink") },
  };
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(22, 1, 50, 5000);
  const pivot = new THREE.Group(); pivot.position.copy(C); scene.add(pivot);
  const skin = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: U, transparent: true,
    vertexShader: `attribute float aRegion, aOrder; varying float vR, vO, vRim; varying vec3 vObj, vN;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.); vec3 nn = normalize(normalMatrix * normal);
        vRim = 1. - abs(dot(nn, normalize(-mv.xyz))); vR = aRegion; vO = aOrder; vObj = position; vN = nn; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uTime, uProg, uLive, uScan, uLo, uHi; uniform vec3 uC, uLav, uInk;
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
        vec3 base = mix(vec3(.62, .63, .67), vec3(.96, .96, .95), key); // soft clay with a form light (draft)
        base = mix(base, vec3(.72, .77, .86), pow(vRim, 2.) * .7); // cool at the rim
        float neck = smoothstep(uLo + 16., uLo + 72., vObj.y);
        float aBase = ((.5 + .3 * (1. - key)) * (.55 + .45 * vR) + .3 * pow(vRim, 3.)) * neck;
        float aLine = line * clamp(strength, 0., 1.) * .9 * neck;
        gl_FragColor = vec4(mix(base, mix(uLav, uInk, locked), aLine / max(aLine + aBase * (1. - aLine), 1e-3)), clamp(aBase + aLine, 0., 1.));
      }`,
  }));
  skin.position.copy(C).negate(); pivot.add(skin);

  const R = Math.max(box.max.x - box.min.x, box.max.z - box.min.z) / 2;
  const { rings, motes } = strandsAndMotes(R, U.uTime, U.uLive);
  pivot.add(...rings.map((r) => r.grp), motes);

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
    t += dt * (still ? 0 : (0.25 + 0.75 * live) * 1.7);
    U.uTime.value = t; U.uLive.value = still ? 0 : live;
    U.uProg.value += ((status === "done" ? 1.2 : job?.progress ?? 0) - U.uProg.value) * Math.min(1, dt * 2.5);
    U.uScan.value = 1.15 - ((t * 0.2) % 1.3);
    pivot.scale.setScalar(1 + 0.02 * Math.sin(t * 1.1) * live);
    pivot.rotation.set(-0.03 + Math.sin(t * 0.29) * 0.05 * live, -0.42 + Math.sin(t * 0.37) * 0.38 * live + 0.1 * settle, 0);
    const dim = (1 - 0.7 * settle) * (status === "failed" ? 0.35 : 1);
    for (const r of rings) {
      if (!still) r.grp.rotation.y += dt * r.spin * (0.3 + 0.7 * live);
      r.mat.uniforms.uA!.value = r.alpha * dim;
    }
    (motes.material as THREE.ShaderMaterial).uniforms.uA!.value = dim;
    renderer.render(scene, camera);
    stage.classList.add("ready");
  };
  raf = requestAnimationFrame(frame);
  return {
    setJob(j) { job = j; },
    stop() { cancelAnimationFrame(raf); ro.disconnect(); disposeTree(scene); renderer.dispose(); renderer.forceContextLoss(); canvas.remove(); },
  };
}
