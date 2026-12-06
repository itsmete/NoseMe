// Shared 3D head for the NoseMe design drafts (editor and compare). PLACEHOLDER, design only:
// the product loads the job's head.glb and tools.json and must not subdivide or invent regions
// (docs/ML_INTERFACE.md sections 1 and 4). Tool moves here are hand-made stand-ins for tools.json.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const TOOLS = [
  { id: 'dorsal_hump',     tr: 'Burun sırtı kemeri',     unit: 'mm', min: -4, max: 2,    step: .1, view: 'right90', level: 'core' },
  { id: 'tip_projection',  tr: 'Burun ucu çıkıklığı',    unit: 'mm', min: -4, max: 4,    step: .1, view: 'right90', level: 'core' },
  { id: 'tip_rotation',    tr: 'Burun ucu kalkıklığı',   unit: 'deg', min: -15, max: 15, step: .5, view: 'right90', level: 'core' },
  { id: 'tip_width',       tr: 'Burun ucu genişliği',    unit: 'mm', min: -3, max: 1,    step: .1, view: 'front',   level: 'core' },
  { id: 'alar_base_width', tr: 'Kanat tabanı genişliği', unit: 'mm', min: -4, max: 2,    step: .1, view: 'below',   level: 'core' },
  { id: 'dorsum_width',    tr: 'Burun sırtı genişliği',  unit: 'mm', min: -2, max: 2,    step: .1, view: 'front',   level: 'core' },
  { id: 'radix_height',    tr: 'Burun kökü',             unit: 'mm', min: -3, max: 3,    step: .1, view: 'right90', level: 'extra' },
  { id: 'nose_length',     tr: 'Burun uzunluğu',         unit: 'mm', min: -5, max: 5,    step: .1, view: 'right90', level: 'extra' },
  { id: 'columella_show',  tr: 'Delikler arası köprü',   unit: 'mm', min: -3, max: 3,    step: .1, view: 'right90', level: 'extra' },
  { id: 'alar_flare',      tr: 'Kanat açıklığı',         unit: 'mm', min: -2, max: 2,    step: .1, view: 'below',   level: 'extra' },
  { id: 'deviation_fix',   tr: 'Eğrilik düzeltme',       unit: 'percent', min: 0, max: 100, step: 1, view: 'front', level: 'extra' },
  { id: 'supratip_break',  tr: 'Uç üstü çukurluğu',      unit: 'mm', min: -2, max: 2,    step: .1, view: 'right45', level: 'extra' },
];
const VIEW_DIR = {
  front: [0, 0, 1], right45: [-.707, 0, .707], right90: [-1, 0, 0],
  left45: [.707, 0, .707], left90: [1, 0, 0], below: [0, -.72, .69],
};

// Invented look for the stand-in head. The real app shows the person's own photo texture instead.
const COL = {
  skin: '#D8AE95', flush: '#C7826F', shade: '#A98A80', light: '#E4BFA8',
  lips: '#AD6A61', lipLine: '#5E3330', hair: '#2E2521', brow: '#3E3029',
  sclera: '#EFEBE6', iris: '#5A4535', pupil: '#141211', accent: '#E8472C',
};
const C = Object.fromEntries(Object.entries(COL).map(([k, v]) => [k, new THREE.Color(v)]));
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

function centroid(pos, idx) {
  const c = V(0, 0, 0); for (const i of idx) c.add(V(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]));
  return c.multiplyScalar(1 / idx.length);
}
// Vertex neighbours (CSR) and edges used by one face only (open borders such as the mouth slit).
function topology(n, f) {
  const deg = new Int32Array(n + 1), edges = new Map();
  for (let k = 0; k < f.length; k += 3) for (let e = 0; e < 3; e++) {
    const a = f[k + e], b = f[k + (e + 1) % 3]; deg[a]++; deg[b]++;
    const key = Math.min(a, b) * n + Math.max(a, b); edges.set(key, (edges.get(key) || 0) + 1);
  }
  const start = new Int32Array(n + 1); for (let i = 0; i < n; i++) start[i + 1] = start[i] + deg[i];
  const fill = start.slice(0, n), list = new Int32Array(start[n]);
  for (let k = 0; k < f.length; k += 3) for (let e = 0; e < 3; e++) {
    const a = f[k + e], b = f[k + (e + 1) % 3]; list[fill[a]++] = b; list[fill[b]++] = a;
  }
  const border = new Uint8Array(n);
  for (const [key, c] of edges) if (c === 1) { border[Math.floor(key / n)] = 1; border[key % n] = 1; }
  return { start, list, border };
}
// Blur a per-vertex value over the surface, so mask edges become soft.
function blur(field, topo, iters) {
  let a = Float32Array.from(field), b = new Float32Array(a.length);
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < a.length; i++) {
      let s = a[i], c = 1;
      for (let k = topo.start[i]; k < topo.start[i + 1]; k++) { s += a[topo.list[k]]; c++; }
      b[i] = s / c;
    }
    [a, b] = [b, a];
  }
  return a;
}
// Smooth value noise in 3D for skin mottling.
function noise3(x, y, z) {
  const h = (i, j, k) => { const s = Math.sin(i * 127.1 + j * 311.7 + k * 74.7) * 43758.5453; return s - Math.floor(s); };
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z), u = x - xi, v = y - yi, w = z - zi;
  const f = t => t * t * (3 - 2 * t), [fu, fv, fw] = [f(u), f(v), f(w)], L = (a, b, t) => a + (b - a) * t;
  return L(L(L(h(xi, yi, zi), h(xi + 1, yi, zi), fu), L(h(xi, yi + 1, zi), h(xi + 1, yi + 1, zi), fu), fv),
           L(L(h(xi, yi, zi + 1), h(xi + 1, yi, zi + 1), fu), L(h(xi, yi + 1, zi + 1), h(xi + 1, yi + 1, zi + 1), fu), fv), fw);
}
// albedo: optional per-vertex sRGB bytes baked from the FLAME texture space mean (CC BY-NC-SA 4.0).
function paintBase(pos, masks, f, albedo, opts = {}) {
  const n = pos.length / 3, col = new Float32Array(pos.length), c = new THREE.Color();
  const topo = topology(n, f);
  const field = k => { const s = new Float32Array(n); for (const i of masks[k]) s[i] = 1; return s; };
  const lips = blur(field('lips'), topo, 10), scalp = blur(field('scalp'), topo, 14);
  const earMask = field('left_ear'); for (const i of masks.right_ear) earMask[i] = 1;
  const earW = blur(earMask, topo, 8);
  // Mouth line: the lips are closed in the template, so take the lip surfaces that turn inward.
  const nz = new Float32Array(n), nl = new Float32Array(n);
  for (let k = 0; k < f.length; k += 3) {
    const [a, b2, c2] = [f[k], f[k + 1], f[k + 2]].map(i => 3 * i);
    const ux = pos[b2] - pos[a], uy = pos[b2 + 1] - pos[a + 1], uz = pos[b2 + 2] - pos[a + 2];
    const vx = pos[c2] - pos[a], vy = pos[c2 + 1] - pos[a + 1], vz = pos[c2 + 2] - pos[a + 2];
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx, l = Math.hypot(cx, cy, cz);
    for (const i of [f[k], f[k + 1], f[k + 2]]) { nz[i] += cz; nl[i] += l; }
  }
  const lipsHard = field('lips'), line = new Float32Array(n);
  const facingZ = i => nz[i] / (nl[i] || 1);
  for (let i = 0; i < n; i++) if ((lipsHard[i] || lips[i] > .15) && facingZ(i) < .35) line[i] = 1;
  const mouthLine = blur(line, topo, 6);
  let mouthY = 0, mc = 0; for (let i = 0; i < n; i++) if (line[i]) { mouthY += pos[3 * i + 1]; mc++; } mouthY /= mc || 1;
  let tip = null; for (const i of masks.nose) if (!tip || pos[3 * i + 2] > tip.z) tip = V(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  const eyes = ['left', 'right'].map(side => ({ s: field(`${side}_eyeball`), c: centroid(pos, masks[`${side}_eyeball`]) }));
  // Hero extras: short hair over the scalp (ragged hairline) and the oily T-zone for the shine map.
  const hairW = new Float32Array(n), oil = new Float32Array(n);
  const earY = opts.hair ? centroid(pos, masks.left_ear).y : 0;
  if (opts.hair) for (let i = 0; i < n; i++) {
    const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const j = .16 * noise3(x / 4, y / 4, z / 4) + .12 * noise3(x / 1.1, y / 1.1, z / 1.1);   // ragged hairline
    hairW[i] = smooth(.12 + j, .58 + j, scalp[i]) * smooth(earY - 34, earY - 14, y + 8 * j)   // the nape stops below the ears
      * (1 - smooth(.04, .3, earW[i]));                                                   // and the ears stay skin, with a thin gap around them
  }
  // Ambient occlusion from how far the surface sits below its smoothed self, at two sizes (folds, sockets).
  const ao = new Float32Array(n).fill(1), cav = new Float32Array(n);
  if (opts.detail) {
    const vn = new Float32Array(3 * n);
    for (let k = 0; k < f.length; k += 3) {
      const [a, b2, c2] = [f[k], f[k + 1], f[k + 2]].map(i => 3 * i);
      const ux = pos[b2] - pos[a], uy = pos[b2 + 1] - pos[a + 1], uz = pos[b2 + 2] - pos[a + 2];
      const vx = pos[c2] - pos[a], vy = pos[c2 + 1] - pos[a + 1], vz = pos[c2 + 2] - pos[a + 2];
      const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
      for (const i of [a, b2, c2]) { vn[i] += cx; vn[i + 1] += cy; vn[i + 2] += cz; }
    }
    const px = new Float32Array(n), py = new Float32Array(n), pz = new Float32Array(n);
    for (let i = 0; i < n; i++) { px[i] = pos[3 * i]; py[i] = pos[3 * i + 1]; pz[i] = pos[3 * i + 2]; }
    const depth = it => { const bx = blur(px, topo, it), by = blur(py, topo, it), bz = blur(pz, topo, it), d = new Float32Array(n);
      for (let i = 0; i < n; i++) { const l = Math.hypot(vn[3 * i], vn[3 * i + 1], vn[3 * i + 2]) || 1;
        d[i] = ((bx[i] - px[i]) * vn[3 * i] + (by[i] - py[i]) * vn[3 * i + 1] + (bz[i] - pz[i]) * vn[3 * i + 2]) / l; }
      return d; };
    const near = depth(6), far = depth(30);
    for (let i = 0; i < n; i++) {
      ao[i] = Math.max(.25, 1 - .32 * smooth(.08, 1.1, near[i]) - .38 * smooth(.6, 6, far[i]) - .35 * smooth(1, 3, near[i]));
      cav[i] = smooth(.15, .9, near[i]);
    }
  }
  if (opts.detail) { const t = field('nose'); for (const i of masks.forehead) t[i] = 1; oil.set(blur(t, topo, 12)); }
  const g = (x, y, z, p, sx, sy, sz) => Math.exp(-(((x - p.x) / sx) ** 2 + ((y - p.y) / sy) ** 2 + ((z - p.z) / sz) ** 2));
  // The mean albedo carries the scalp's dark tone onto the ears. Ears take the cheek's skin instead, a touch redder.
  const earSkin = new THREE.Color(), cheek = new THREE.Color();
  if (albedo) {
    let k = 0; const skip = new Uint8Array(n);
    for (const m of ['scalp', 'left_ear', 'right_ear', 'left_eyeball', 'right_eyeball', 'lips', 'neck']) for (const i of masks[m]) skip[i] = 1;
    for (let i = 0; i < n; i++) if (!skip[i] && Math.abs(pos[3 * i]) > 40 && scalp[i] < .05) {
      cheek.setRGB(albedo[3 * i] / 255, albedo[3 * i + 1] / 255, albedo[3 * i + 2] / 255, THREE.SRGBColorSpace); earSkin.r += cheek.r; earSkin.g += cheek.g; earSkin.b += cheek.b; k++; }
    earSkin.multiplyScalar(1 / (k || 1)).lerp(C.flush, .12).multiplyScalar(.96);
  }
  for (let i = 0; i < n; i++) {
    const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const eye = eyes.find(e => e.s[i]);
    if (eye) {
      const d = V(x, y, z).sub(eye.c).normalize(), th = Math.acos(Math.min(1, d.z));
      c.copy(C.sclera).lerp(C.shade, smooth(.9, 1.6, th) * .5);
      if (th < .5) c.copy(C.iris).lerp(C.pupil, smooth(.32, .5, th) * .6).lerp(C.light, noise3(th * 40, Math.atan2(d.y, d.x) * 6, 0) * .12);
      if (th < .19) c.copy(C.pupil);
      if (opts.detail) c.lerp(C.flush, smooth(.7, 1.5, th) * .45).multiplyScalar(.8);        // sclera: not paper white, pinker at the lids
    } else if (albedo) {
      c.setRGB(albedo[3 * i] / 255, albedo[3 * i + 1] / 255, albedo[3 * i + 2] / 255, THREE.SRGBColorSpace);
      const ear = smooth(.05, .45, earW[i]) * (1 - smooth(.55, .85, scalp[i]) * (1 - smooth(.3, .6, earW[i])));
      if (ear > 0) c.lerp(earSkin, ear * smooth(.0, .12, earSkin.r + earSkin.g - c.r - c.g));   // only where darker than skin
      c.multiplyScalar(.97 + .05 * noise3(x / 2.5, y / 2.5, z / 2.5));                     // fine skin grain
      c.lerp(C.lips, smooth(.62, .9, lips[i]) * .16);                                     // a little lip color, on the lips only
      c.lerp(C.lipLine, smooth(.04, .45, mouthLine[i]) * .8);                              // closed mouth line
      if (opts.hair) c.lerp(C.hair, hairW[i] * (.78 + .16 * noise3(x / 1.2, y / 1.2, z / 1.2)));   // short cropped hair
      if (opts.detail) { c.multiplyScalar(ao[i]); cav[i] = Math.max(cav[i], smooth(.04, .45, mouthLine[i])); }
    } else {
      c.copy(C.skin);
      c.lerp(C.light, smooth(tip.y + 30, tip.y + 70, y) * .35);                                   // forehead a bit lighter
      let flush = g(x, y, z, tip, 11, 10, 10) * .3 + earW[i] * .3;                                // nose tip, ears
      for (const e of eyes) {
        flush += g(Math.abs(x), y, z, V(Math.abs(e.c.x) + 4, e.c.y - 30, e.c.z), 22, 18, 30) * .14; // cheeks
        c.lerp(C.shade, g(x, y, z, V(e.c.x, e.c.y - 11, e.c.z + 8), 13, 5, 10) * .35);           // under the eyes
      }
      c.lerp(C.flush, Math.min(.6, flush));
      const m = noise3(x / 9, y / 9, z / 9) * .7 + noise3(x / 2.5, y / 2.5, z / 2.5) * .3;        // mottling
      c.multiplyScalar(.95 + m * .09);
      c.lerp(C.light, smooth(.2, .38, lips[i]) * (1 - smooth(.38, .5, lips[i])) * smooth(.4, .7, facingZ(i)) * .35);   // white roll along the border
      c.lerp(C.lips, smooth(.42, .68, lips[i]) * .85);
      if (y > mouthY) c.multiplyScalar(1 - smooth(.42, .68, lips[i]) * .12);              // upper lip sits in shade
      c.lerp(C.lipLine, smooth(.04, .45, mouthLine[i]) * .85);
      for (const e of eyes) {
        const dx = (x - e.c.x) * Math.sign(e.c.x) + 3, arch = 1 - (dx / 24) ** 2;                 // brows
        const w = Math.exp(-(((y - (e.c.y + 15 + 3 * arch - dx * .05)) / 3) ** 2)) * smooth(0, .3, arch) * smooth(e.c.z, e.c.z + 8, z);
        c.lerp(C.brow, w * (.65 + .3 * noise3(x * .9, y * 1.8, z)));
      }
      c.lerp(C.hair, smooth(.25, .7, scalp[i]) * (1 - smooth(.04, .3, earW[i])) * (.85 + .1 * noise3(x / 3, y / 3, z / 3)));
    }
    col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b;
  }
  col.hair = hairW; col.oil = oil; col.cav = cav;
  return col;
}

function nearestIndex(pos, idx, p) {
  let best = -1, bd = Infinity;
  for (const i of idx) { const d = (pos[3 * i] - p.x) ** 2 + (pos[3 * i + 1] - p.y) ** 2 + (pos[3 * i + 2] - p.z) ** 2; if (d < bd) { bd = d; best = i; } }
  return best;
}
function buildRig(pos, masks, faces, given = {}) {
  const weights = {}; let rig;
  const n = pos.length / 3, at = i => V(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  let P = given.P || null; if (!P) for (const i of masks.nose) if (!P || pos[3 * i + 2] > P.z) P = at(i);       // pronasale
  const pick = (ok, score) => { let b = null, bs = Infinity; for (let i = 0; i < n; i++) { const v = at(i); if (ok(v) && score(v) < bs) { bs = score(v); b = v; } } return b; };
  const N = given.N || pick(v => Math.abs(v.x) < 1.5 && v.y > P.y + 15 && v.y < P.y + 45 && v.z > P.z - 40, v => v.z);   // nasion
  const Sn = given.Sn || pick(v => Math.abs(v.x) < 1.5 && v.y > P.y - 28 && v.y < P.y - 6 && v.z > P.z - 45, v => v.z);  // subnasale
  const dir = P.clone().sub(N).normalize();                         // along the dorsum, root to tip
  const out = V(0, dir.z, -dir.y); if (out.z < 0) out.negate();     // dorsum normal, away from the face
  const D = N.clone().lerp(P, .42), ST = N.clone().lerp(P, .8), Cm = V(0, (P.y + Sn.y) / 2 - 1, (P.z + Sn.z) / 2);
  const pivot = V(0, Sn.y + 4, Sn.z - 6);
  const alar = s => V(s * 16, P.y - 6, P.z - 25), alarBase = s => V(s * 16, P.y - 9, P.z - 27);
  rig = { P, N, Sn, target: V(0, P.y - 8, P.z - 40) };
  // Each tool: weight centers (sigmas in mm), how it moves, and its arrows (anchor, direction).
  rig.tools = {
    dorsal_hump:     { c: [[D, [7, 9, 8]]], move: { vec: out }, arrows: [{ at: D.clone().addScaledVector(out, 15), u: out }] },
    tip_projection:  { c: [[P, [10, 9, 9]]], move: { vec: V(0, 0, 1) }, arrows: [{ at: P.clone().add(V(0, 0, 16)), u: V(0, 0, 1) }] },
    tip_rotation:    { c: [[P, [12, 11, 10]]], move: { rotate: pivot }, arrows: [{ arc: pivot }] },
    tip_width:       { c: [[P.clone().add(V(0, 0, -3)), [9, 7, 8]]], move: { width: 3 }, arrows: [-1, 1].map(s => ({ at: P.clone().add(V(s * 17, 0, -6)), u: V(s, 0, 0) })) },
    alar_base_width: { c: [-1, 1].map(s => [alarBase(s), [7, 6, 7]]), move: { width: 4 }, arrows: [-1, 1].map(s => ({ at: alarBase(s).add(V(s * 12, 0, 0)), u: V(s, 0, 0) })) },
    dorsum_width:    { c: [[D, [10, 12, 8]]], move: { width: 3 }, arrows: [-1, 1].map(s => ({ at: D.clone().add(V(s * 14, 0, -4)), u: V(s, 0, 0) })) },
    radix_height:    { c: [[N, [8, 7, 8]]], move: { vec: V(0, 0, 1) }, arrows: [{ at: N.clone().add(V(0, 0, 15)), u: V(0, 0, 1) }] },
    nose_length:     { c: [[P, [14, 12, 12]]], move: { vec: dir }, arrows: [{ at: P.clone().addScaledVector(dir, 16), u: dir }] },
    columella_show:  { c: [[Cm, [5, 6, 7]]], move: { vec: V(0, -1, 0) }, arrows: [{ at: Cm.clone().add(V(0, -13, 6)), u: V(0, -1, 0) }] },
    alar_flare:      { c: [-1, 1].map(s => [alar(s), [6, 7, 6]]), move: { width: 4 }, arrows: [-1, 1].map(s => ({ at: alar(s).add(V(s * 11, 0, 0)), u: V(s, 0, 0) })) },
    deviation_fix:   { c: [[N.clone().lerp(P, .5), [10, 30, 12]]], move: null, arrows: [{ at: N.clone().lerp(P, .5).add(V(14, 0, 6)), u: V(-1, 0, 0) }], guide: [N.clone().add(V(0, 10, 2)), Sn.clone().add(V(0, -10, 4))] },
    supratip_break:  { c: [[ST, [7, 5, 6]]], move: { vec: out.clone().negate() }, arrows: [{ at: ST.clone().addScaledVector(out, 13), u: out.clone().negate() }] },
  };
  const skip = new Uint8Array(n); for (const i of [...masks.left_eyeball, ...masks.right_eyeball]) skip[i] = 1;
  for (const [id, spec] of Object.entries(rig.tools)) {
    const idx = [], w = [], full = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (skip[i]) continue;
      let best = 0;
      for (const [c, [sx, sy, sz]] of spec.c) {
        const e = ((pos[3 * i] - c.x) / sx) ** 2 + ((pos[3 * i + 1] - c.y) / sy) ** 2 + ((pos[3 * i + 2] - c.z) / sz) ** 2;
        if (e < 5) best = Math.max(best, Math.exp(-e));
      }
      if (best > .01) { idx.push(i); w.push(best); full[i] = best; }
    }
    // Faces that cross the boundary level: the only ones the outline needs.
    const T = .2, cross = [];
    for (let f = 0; f < faces.length; f += 3) {
      const a = full[faces[f]] > T, b = full[faces[f + 1]] > T, c = full[faces[f + 2]] > T;
      if (a !== b || b !== c) cross.push(f);
    }
    for (const a of spec.arrows) {
      a.surf = nearestIndex(pos, idx, a.arc ? P : a.at);
      // The double arrow is 2 × 9 mm round its anchor: at 12 mm out, its inner tip stops about 3 mm off the skin
      // instead of floating a centimetre away (row 22 polish).
      if (!a.arc) { const S = V(pos[3 * a.surf], pos[3 * a.surf + 1], pos[3 * a.surf + 2]), d = a.at.clone().sub(S);
        if (d.length() > 12) a.at = S.addScaledVector(d.normalize(), 12); }
    }
    weights[id] = { idx, w, full, cross };
  }
  return { rig, weights };
}

// Ids, labels, units, ranges and reference views: docs/ML_INTERFACE.md section 5.
export { TOOLS, VIEW_DIR, C as COLORS };

/* ---------- tool moves (stand-in for noseme_ml.tools.apply_tools) ---------- */
export function applyTools(head, values, out) {
  const { base, rig, weights } = head;
  out.set(base);
  const tmp = V(0, 0, 0), q = new THREE.Quaternion(), axis = V(-1, 0, 0);
  for (const t of TOOLS) {
    const v = values[t.id], spec = rig.tools[t.id];
    if (!v || !spec.move) continue;
    const { idx, w } = weights[t.id], m = spec.move;
    for (let k = 0; k < idx.length; k++) {
      const a = 3 * idx[k];
      if (m.vectors) { const u = m.vectors[k]; out[a] += v * w[k] * u[0]; out[a + 1] += v * w[k] * u[1]; out[a + 2] += v * w[k] * u[2]; }
      else if (m.axis) {
        q.setFromAxisAngle(m.axis, THREE.MathUtils.degToRad(v * w[k]));
        tmp.set(base[a], base[a + 1], base[a + 2]).sub(m.pivot).applyQuaternion(q).add(m.pivot);
        out[a] += tmp.x - base[a]; out[a + 1] += tmp.y - base[a + 1]; out[a + 2] += tmp.z - base[a + 2];
      }
      else if (m.vec) { out[a] += v * w[k] * m.vec.x; out[a + 1] += v * w[k] * m.vec.y; out[a + 2] += v * w[k] * m.vec.z; }
      else if (m.width) { out[a] += Math.tanh(base[a] / m.width) * v / 2 * w[k]; }
      else if (m.rotate) {
        q.setFromAxisAngle(axis, THREE.MathUtils.degToRad(v * w[k]));   // + lifts the tip (axis -X, PR #26)
        tmp.set(base[a], base[a + 1], base[a + 2]).sub(m.rotate).applyQuaternion(q).add(m.rotate);
        out[a] += tmp.x - base[a]; out[a + 1] += tmp.y - base[a + 1]; out[a + 2] += tmp.z - base[a + 2];
      }
    }
  }
  return out;
}

/* ---------- landmarks (names as in landmarks.json) and measures (docs/AESTHETICS.md section 3) ---------- */
function findLandmarks(pos, masks, rig) {
  const n = pos.length / 3, at = i => V(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  const noseSet = new Set(masks.nose);
  const best = (ok, score) => { let b = -1, bs = Infinity; for (let i = 0; i < n; i++) { const v = at(i); if (ok(v, i)) { const s = score(v); if (s < bs) { bs = s; b = i; } } } return b; };
  const near = p => best(() => true, v => v.distanceToSquared(p));
  const eye = new Set([...masks.left_eyeball, ...masks.right_eyeball]);
  const { P, N, Sn } = rig, mid = v => Math.abs(v.x) < 1.5;
  let my = 0; for (const i of masks.lips) my += pos[3 * i + 1]; my /= masks.lips.length;   // mouth line height
  const ec = side => { const ids = masks[`${side}_eyeball`]; const c = V(0, 0, 0); for (const i of ids) c.add(at(i)); return c.multiplyScalar(1 / ids.length); };
  const L = {
    nasion: near(N), pronasale: near(P), subnasale: near(Sn),
    glabella: best(v => mid(v) && v.y > N.y + 8 && v.y < N.y + 30, v => -v.z),
    // columella: two points on its underside give the columella tangent (the corner at subnasale is rounded)
    columella: best(v => mid(v) && Math.abs(v.z - (Sn.z + 3)) < .6 && v.y > Sn.y && v.y < P.y, v => v.y),
    columella_tip: best(v => mid(v) && Math.abs(v.z - (P.z - 4)) < .6 && v.y > Sn.y && v.y < P.y, v => v.y),
    labrale_superius: best(v => mid(v) && v.y > my && v.y < Sn.y - 3, v => -v.z),
    pogonion: best(v => mid(v) && v.y < my - 25 && v.y > my - 60, v => -v.z),
    alar_crease_left: near(V(16, P.y - 9, P.z - 27)), alar_crease_right: near(V(-16, P.y - 9, P.z - 27)),
    alar_left: best((v, i) => noseSet.has(i) && v.x > 8 && v.y > P.y - 14 && v.y < P.y + 2, v => -v.x),
    alar_right: best((v, i) => noseSet.has(i) && v.x < -8 && v.y > P.y - 14 && v.y < P.y + 2, v => v.x),
  };
  for (const side of ['left', 'right']) {
    const c = ec(side), p = c.clone().add(V(-Math.sign(c.x) * 13, 0, 3));
    L[`endocanthion_${side}`] = best((v) => v.distanceToSquared(p) < 400, v => v.distanceToSquared(p));
  }
  for (const i of Object.values(L)) if (eye.has(i)) console.warn('landmark on an eyeball');
  return L;
}
export function landmarkPoints(head, positions) {
  const out = {};
  for (const [k, i] of Object.entries(head.landmarks)) out[k] = V(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
  return out;
}
const deg = r => r * 180 / Math.PI;
const yz = v => new THREE.Vector2(v.z, v.y);   // profile plane: z forward, y up
const angleAt = (b, a, c) => deg(yz(a).sub(yz(b)).angle() - yz(c).sub(yz(b)).angle() + 4 * Math.PI) % 360;
const angle2 = (b, a, c) => { const x = angleAt(b, a, c); return x > 180 ? 360 - x : x; };
export const MEASURES = [
  { id: 'nasofrontal', unit: 'deg', bands: { general: [115, 130] }, wide: { min: 105, note: 'lowRadix' } },
  { id: 'nasolabial', unit: 'deg', bands: { general: [90, 105], female: [100, 105], male: [90, 95] }, wide: { max: 120, note: 'overRotated' } },
  { id: 'nasofacial', unit: 'deg', bands: { general: [30, 40] } },
  { id: 'nasomental', unit: 'deg', bands: { general: [120, 132] } },
  { id: 'goode', unit: 'ratio', bands: { general: [.55, .60] }, wide: { max: .67, note: 'overProjected' } },
  { id: 'eline', unit: 'mm', bands: { general: [-6, -2] } },
  { id: 'chin', unit: 'mm', bands: { general: [-4, 2], female: [-4, 0], male: [-2, 2] } },
  { id: 'alarIntercanthal', unit: 'ratio', bands: { general: [.9, 1.1] } },
];
export function measure(p) {
  const crease = p.alar_crease_left.clone().add(p.alar_crease_right).multiplyScalar(.5);
  const eDir = yz(p.pogonion).sub(yz(p.pronasale)).normalize(), eN = new THREE.Vector2(eDir.y, -eDir.x);   // forward normal
  if (eN.x < 0) eN.negate();
  const gp = yz(p.pogonion).sub(yz(p.glabella)).normalize(), np = yz(p.pronasale).sub(yz(p.nasion)).normalize();
  return {
    nasofrontal: angle2(p.nasion, p.glabella, p.pronasale),
    nasolabial: (() => { const c = yz(p.columella_tip).sub(yz(p.columella)), l = yz(p.labrale_superius).sub(yz(p.subnasale)); return deg(Math.acos(c.normalize().dot(l.normalize()))); })(),
    nasofacial: deg(Math.acos(Math.min(1, Math.abs(gp.dot(np))))),
    nasomental: angle2(p.pronasale, p.nasion, p.pogonion),
    goode: (p.pronasale.z - crease.z) / p.nasion.distanceTo(p.pronasale),
    eline: yz(p.labrale_superius).sub(yz(p.pronasale)).dot(eN),
    chin: p.pogonion.z - p.nasion.z,
    alarIntercanthal: p.alar_left.distanceTo(p.alar_right) / p.endocanthion_left.distanceTo(p.endocanthion_right),
  };
}

/* ---------- İyileştir: tool values that bring the measures into a band (MC, 6 Dec) ---------- */
// A copy of the head with only its landmark vertices, so a search can apply the tools thousands of times cheaply.
// Also keeps the midline of the dorsum (where the hump tool moves the most), for the dorsal line.
function landmarkHead(head) {
  const hw = head.weights.dorsal_hump, dorsum = [];
  if (hw) for (let k = 0; k < hw.idx.length; k++) if (hw.w[k] > .6 && Math.abs(head.base[3 * hw.idx[k]]) < 2) dorsum.push(hw.idx[k]);
  const ids = [...new Set([...Object.values(head.landmarks), ...dorsum])], at = new Map(ids.map((g, j) => [g, j]));
  const base = new Float32Array(3 * ids.length);
  ids.forEach((g, j) => base.set(head.base.subarray(3 * g, 3 * g + 3), 3 * j));
  const weights = {}, tools = {};
  for (const t of TOOLS) {
    const wt = head.weights[t.id], spec = head.rig.tools[t.id];
    if (!wt || !spec?.move) { tools[t.id] = { move: null }; continue; }
    const idx = [], w = [], vectors = [];
    for (let k = 0; k < wt.idx.length; k++) {
      const j = at.get(wt.idx[k]); if (j === undefined) continue;
      idx.push(j); w.push(wt.w[k]); if (spec.move.vectors) vectors.push(spec.move.vectors[k]);
    }
    weights[t.id] = { idx, w }; tools[t.id] = { ...spec, move: spec.move.vectors ? { ...spec.move, vectors } : spec.move };
  }
  const landmarks = Object.fromEntries(Object.entries(head.landmarks).map(([k, g]) => [k, at.get(g)]));
  return { base, weights, rig: { ...head.rig, tools }, landmarks, dorsum: dorsum.map(g => at.get(g)) };
}
// The dorsal line: how far the dorsum rises above the line from nasion to tip, in mm (the hump; negative is a
// slight scoop). Not one of the panel's measures, so İyileştir aims for it on its own: a straight or slightly scooped
// dorsum for women, straight to a hint of a hump for men.
const DORSUM = { general: [-1, .5], female: [-1.5, 0], male: [-.5, 1] };
function dorsalRise(lh, pos) {
  const p = lh.landmarks, at = i => new THREE.Vector2(pos[3 * i + 2], pos[3 * i + 1]);
  const N = at(p.nasion), d = at(p.pronasale).sub(N), len = d.length(), out = new THREE.Vector2(-d.y, d.x).divideScalar(len);
  if (out.x < 0) out.negate();   // toward the front
  let rise = -Infinity; for (const i of lh.dorsum) rise = Math.max(rise, at(i).sub(N).dot(out));
  return lh.dorsum.length ? rise : 0;
}
// The values nearest to `start` that put each measure inside its band (female, male or general; a measure without
// that band uses general). The goal sits 15 % inside the band's edges; a small pull back to `start` keeps the tools
// that move no measure where they are. Coordinate descent, coarse to the tool's own step. Returns the values and how
// many measures are in band before and after.
export function idealValues(head, start, band = 'general') {
  const lh = landmarkHead(head), out = new Float32Array(lh.base.length);
  const goal = MEASURES.map(m => { const [lo, hi] = m.bands[band] || m.bands.general, pad = (hi - lo) * .15;
    return { id: m.id, lo, hi, a: lo + pad, b: hi - pad, s: hi - lo }; });
  const [dlo, dhi] = DORSUM[band] || DORSUM.general;
  goal.push({ id: 'dorsum', lo: dlo, hi: dhi, a: dlo + (dhi - dlo) * .15, b: dhi - (dhi - dlo) * .15, s: dhi - dlo, own: true });
  const measured = v => { const pos = applyTools(lh, v, out); return { ...measure(landmarkPoints(lh, pos)), dorsum: dorsalRise(lh, pos) }; };
  const inBand = mv => goal.filter(g => !g.own && mv[g.id] >= g.lo - 1e-6 && mv[g.id] <= g.hi + 1e-6).length;
  // Each measure out of its band costs 1, so the count in band comes first; within that, the distance to the goal,
  // capped, so a measure no nose tool can reach (the chin) does not pull the others along.
  const cost = v => {
    const mv = measured(v); let c = 0;
    for (const g of goal) { const x = mv[g.id], d = x < g.a ? g.a - x : x > g.b ? x - g.b : 0;
      c += (x < g.lo || x > g.hi ? 1 : 0) + Math.min((d / g.s) ** 2, 1); }
    for (const t of TOOLS) c += .02 * ((v[t.id] - start[t.id]) / (t.max - t.min)) ** 2;
    return c;
  };
  const snap = (t, x) => +(Math.round(Math.min(t.max, Math.max(t.min, x)) / t.step) * t.step).toFixed(2);
  const v = { ...start }; let best = cost(v);
  for (let frac = 1 / 4; frac >= 1 / 128; frac /= 2) {
    for (let pass = 0, moved = true; moved && pass < 24; pass++) {
      moved = false;
      for (const t of TOOLS) {
        const step = Math.max(t.step, (t.max - t.min) * frac);
        for (const dir of [1, -1]) {
          const old = v[t.id], x = snap(t, old + dir * step); if (x === old) continue;
          v[t.id] = x; const c = cost(v);
          if (c < best - 1e-9) { best = c; moved = true; } else v[t.id] = old;
        }
      }
    }
  }
  return { values: v, before: inBand(measured(start)), after: inBand(measured(v)), total: MEASURES.length,
    changed: TOOLS.some(t => v[t.id] !== start[t.id]) };
}

/* ---------- idea trials (prototype, MC 6 Dec): fast measures and one vertex's move ---------- */
// The measures (and the dorsal rise) for any tool values, on the landmark-only copy: cheap enough per frame.
export function measurer(head) {
  const lh = landmarkHead(head), out = new Float32Array(lh.base.length);
  return v => { const pos = applyTools(lh, v, out); return { ...measure(landmarkPoints(lh, pos)), dorsum: dorsalRise(lh, pos) }; };
}
export { DORSUM };
// How vertex i moves when tool `id` goes from 0 to 1 (its unit), alone: for dragging a handle on the nose.
export function unitMove(head, id, i) {
  const wt = head.weights[id], k = wt ? wt.idx.indexOf(i) : -1, spec = head.rig.tools[id];
  if (k < 0 || !spec?.move) return V(0, 0, 0);
  const mini = { base: head.base.slice(3 * i, 3 * i + 3), weights: {}, rig: { ...head.rig, tools: { ...head.rig.tools } } };
  for (const t of TOOLS) mini.weights[t.id] = { idx: [], w: [] };
  mini.weights[id] = { idx: [0], w: [wt.w[k]] };
  if (spec.move.vectors) mini.rig.tools[id] = { ...spec, move: { ...spec.move, vectors: [spec.move.vectors[k]] } };
  const out = new Float32Array(3); applyTools(mini, { [id]: 1 }, out);
  return V(out[0] - mini.base[0], out[1] - mini.base[1], out[2] - mini.base[2]);
}

/* ---------- loading, mesh and look ---------- */
export async function loadHead(url, opts = {}) {
  const d = await (await fetch(url)).json();
  const base = new Float32Array(d.positions_mm);
  // Eyeball faces go last, so they can take a glossy material (geometry group 1).
  const eye = new Uint8Array(base.length / 3); for (const i of [...d.masks.left_eyeball, ...d.masks.right_eyeball]) eye[i] = 1;
  const skinF = [], eyeF = [];
  for (let k = 0; k < d.faces.length; k += 3) (eye[d.faces[k]] ? eyeF : skinF).push(d.faces[k], d.faces[k + 1], d.faces[k + 2]);
  const faces = skinF.concat(eyeF);
  const color = paintBase(base, d.masks, faces, d.albedo, opts);
  const { rig, weights } = buildRig(base, d.masks, faces);
  const landmarks = findLandmarks(base, d.masks, rig);
  const nose = new Uint8Array(base.length / 3); for (const i of d.masks.nose) nose[i] = 1;
  return { base, faces, skinCount: skinF.length, eyeCount: eyeF.length, color, rig, weights, masks: d.masks, landmarks, nose };
}
// The template's mouth is a slit: an open border. Drawn one-sided, the page showed through it as a pale line.
// Both sides are drawn and the inside is dark, like a closed mouth.
const INSIDE = 'vec3(.12, .065, .06)';
function darkInside(mat) {
  mat.side = THREE.DoubleSide;
  mat.onBeforeCompile = sh => { sh.fragmentShader = sh.fragmentShader.replace('#include <dithering_fragment>', `#include <dithering_fragment>
    if (!gl_FrontFacing) gl_FragColor.rgb = ${INSIDE};`); };
  return mat;
}
export function makeMesh(head, index) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(head.base.slice(), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(head.color.slice(), 3));
  geo.setIndex(index || head.faces);
  geo.addGroup(0, head.skinCount, 0); geo.addGroup(head.skinCount, head.eyeCount, 1);
  geo.computeVertexNormals();
  // The working screens (editor, compare, sheet) wear the home page's skin: pores, oily T-zone, no shine in folds,
  // a warm rim (DECISIONS row 22, realism). Without the detail maps (a head loaded without `detail`) it stays plain.
  const c = head.color;
  if (c.oil && c.hair && c.cav) {
    geo.setAttribute('oil', new THREE.BufferAttribute(c.oil, 1));
    geo.setAttribute('hair', new THREE.BufferAttribute(c.hair, 1));
    geo.setAttribute('cav', new THREE.BufferAttribute(c.cav, 1));
  }
  const skin = c.oil && c.hair && c.cav
    ? heroPatch(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .5, specularIntensity: .55, envMapIntensity: .3, side: THREE.DoubleSide }), true)
    : darkInside(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .5, metalness: 0, clearcoat: .04, clearcoatRoughness: .5, envMapIntensity: .3 }));
  const gloss = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .12, clearcoat: 1, clearcoatRoughness: .04, envMapIntensity: .6 });
  // A finished job's own photo texture (live prototype): the map carries the colour; vertex colours go white.
  if (head.texture) {
    geo.setAttribute('uv', new THREE.BufferAttribute(head.uv, 2));
    geo.attributes.color.array.fill(1);
    for (const m of [skin, gloss]) m.map = head.texture;
    skin.roughness = .58; skin.envMapIntensity = .18;
  }
  return { geo, mesh: new THREE.Mesh(geo, [skin, gloss]) };
}
// Neutral tone mapping keeps skin colors; portrait lights turn with the camera.
export function setupLook(renderer, scene, camera) {
  renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = .9;
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
  scene.add(new THREE.HemisphereLight(0xfff6ee, 0x8d8079, .3));
  for (const [color, power, x, y, z] of [[0xfff0e4, 1.9, .95, .55, .75], [0xdde6ff, .35, -1, .15, .6], [0xffffff, .6, -.2, .7, -1]]) {
    const l = new THREE.DirectionalLight(color, power); l.position.set(x, y, z); camera.add(l);
  }
}

/* ---------- hero look (home page): studio lights, skin micro-detail, scan-in reveal ---------- */
// Skin detail is procedural (pores, fine undulation) in object space, so it needs no UVs; it fades out when a
// pore gets smaller than a pixel. Roughness drops on the T-zone and rises on hair. Edges warm up a little,
// a cheap stand-in for light passing through skin (ears, nostrils).
const GLSL_NOISE = `
varying vec3 vObj; varying float vOil, vHair, vCav;
uniform float uCut, uBand; uniform vec3 uScan;
float h3(vec3 p) { p = fract(p * .3183099 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vnoise(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3. - 2. * f);
  return mix(mix(mix(h3(i), h3(i + vec3(1,0,0)), f.x), mix(h3(i + vec3(0,1,0)), h3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(h3(i + vec3(0,0,1)), h3(i + vec3(1,0,1)), f.x), mix(h3(i + vec3(0,1,1)), h3(i + vec3(1,1,1)), f.x), f.y), f.z); }
vec3 bumpN(vec3 sp, vec3 sn, float h, float fd) {
  vec3 sx = dFdx(sp), sy = dFdy(sp), r1 = cross(sy, sn), r2 = cross(sn, sx);
  float det = dot(sx, r1) * fd; vec3 g = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);
  return normalize(abs(det) * sn - g); }
`;
// sat: how much colour the skin keeps; the FLAME vertex colours are calmed (.86), a real skin texture keeps all of it.
function heroPatch(mat, skin, { sat = .86 } = {}) {
  mat.userData.u = { uCut: { value: -1e4 }, uBand: { value: 16 }, uScan: { value: new THREE.Color('#7686A8') } };
  mat.customProgramCacheKey = () => 'hero' + (skin ? 1 : 0) + sat;
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, mat.userData.u);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float oil, hair, cav; varying vec3 vObj; varying float vOil, vHair, vCav;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvObj = position; vOil = oil; vHair = hair; vCav = cav;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\n' + GLSL_NOISE)
      .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
        float cutD = vObj.y - uCut, scanLn = 0.;
        if (cutD < -uBand) discard;
        if (cutD < 0.) { float fy = abs(fract(vObj.y / 1.5) - .5), w = fwidth(vObj.y / 1.5);
          scanLn = 1. - smoothstep(w * .4, w * 1.1, fy); if (scanLn < .05) discard; }`)
      .replace('#include <dithering_fragment>', `#include <dithering_fragment>
        if (cutD < 0.) gl_FragColor = vec4(uScan, 1.) * (.45 + .55 * (1. + cutD / uBand));
        gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(1.), (1. - smoothstep(0., 1.4, abs(cutD))) * .85);
        if (!gl_FrontFacing && cutD >= 0.) gl_FragColor.rgb = ${INSIDE};`);
    if (!skin) return;
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        float px = length(fwidth(vObj));                                   // mm per pixel
        float pores = smoothstep(.55, .92, vnoise(vObj * 1.7)) * (1. - smoothstep(.18, .5, px)) * (1. - vHair);
        float hgt = -.045 * pores + .07 * vnoise(vObj * .45) + .03 * vnoise(vObj * 1.1 + 7.)
                  + .05 * vHair * vnoise(vObj * vec3(3.2, .9, 3.2)) * (1. - smoothstep(.2, .6, px));
        normal = bumpN(-vViewPosition, normal, hgt, faceDirection);`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(.58, .42, smoothstep(.1, .7, vOil)) + .08 * vnoise(vObj * .6) - .04;
        roughnessFactor = mix(roughnessFactor, .82, vHair);`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        // Hairline (row 22 polish): the vertex mask is a smooth curve a few mm wide, a helmet edge. Per pixel, short
        // strands (noise stretched along Y) push hair out past it and let skin through inside it, and the hair gets
        // darker and lighter patches. Fades out when a strand gets smaller than a pixel.
        { float hn = vnoise(vObj * vec3(3.4, 1.1, 3.4)), hl = vnoise(vObj * .3), hpx = length(fwidth(vObj));
          float cov = smoothstep(.05, .95, vHair + (hn - .5) * .45 + (hl - .5) * .4);
          float edge = smoothstep(.0, .25, vHair) * (1. - smoothstep(.7, .98, vHair)) * (1. - smoothstep(.3, .8, hpx));
          diffuseColor.rgb = mix(diffuseColor.rgb, cov > vHair ? vec3(.027, .018, .015) : vec3(.58, .31, .21), abs(cov - vHair) * edge * .7);
          diffuseColor.rgb *= mix(1., .82 + .36 * hl, vHair); }
        diffuseColor.rgb = mix(vec3(dot(diffuseColor.rgb, vec3(.3, .59, .11))), diffuseColor.rgb, ${sat.toFixed(2)});   // studio skin, less orange`)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
        material.specularColor *= 1. - vCav; material.specularF90 *= 1. - vCav;                // no shine inside folds and the mouth line`)
      .replace('#include <opaque_fragment>', `float rimS = pow(1. - saturate(dot(normal, normalize(vViewPosition))), 3.);
        outgoingLight += diffuseColor.rgb * vec3(.62, .16, .08) * rimS * .3 * (1. - vHair) * (1. - vCav);
        #include <opaque_fragment>`);
  };
  return mat;
}
export function makeHeroMesh(head) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(head.base.slice(), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(head.color.slice(), 3));
  geo.setAttribute('oil', new THREE.BufferAttribute(head.color.oil, 1));
  geo.setAttribute('hair', new THREE.BufferAttribute(head.color.hair, 1));
  geo.setAttribute('cav', new THREE.BufferAttribute(head.color.cav, 1));
  geo.setIndex(head.faces);
  geo.addGroup(0, head.skinCount, 0); geo.addGroup(head.skinCount, head.eyeCount, 1);
  geo.computeVertexNormals();
  const skin = heroPatch(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .5, specularIntensity: .55, envMapIntensity: .16, side: THREE.DoubleSide }), true);
  const gloss = heroPatch(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .1, clearcoat: 1, clearcoatRoughness: .03, envMapIntensity: .7 }), false);
  const mesh = new THREE.Mesh(geo, [skin, gloss]);
  mesh.castShadow = mesh.receiveShadow = true;
  const setCut = (y, band) => { for (const m of mesh.material) { m.userData.u.uCut.value = y; if (band) m.userData.u.uBand.value = band; } };
  return { geo, mesh, setCut };
}
// Studio portrait: lights stay in the world while the head turns, so light and shadow move across the face.
export function setupStudio(renderer, scene, center) {
  renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = .88;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
  scene.add(new THREE.HemisphereLight(0xfff4ec, 0xa8968a, .14));
  const lights = [
    [0xfff0e2, 2.9, -.85, .95, .6, true],     // key, warm, higher and a little more frontal: cheekbone, brow and the shade under the nose (MC, 6 Dec)
    [0xdfe7ff, .22, 1, .05, .5],              // fill, cool and soft, keeps the shadow side open
    [0xffffff, 1.9, -.95, .35, -.85],         // rim left
    [0xfff6ee, .8, .95, .45, -.75],           // rim right, weaker: the turned-away cheek keeps its shade
  ];
  for (const [color, power, x, y, z, shadow] of lights) {
    const l = new THREE.DirectionalLight(color, power);
    l.position.copy(center).add(V(x, y, z).multiplyScalar(600)); l.target.position.copy(center);
    scene.add(l, l.target);
    if (shadow) {
      l.castShadow = true; l.shadow.mapSize.set(2048, 2048);
      Object.assign(l.shadow.camera, { left: -170, right: 170, top: 170, bottom: -170, near: 200, far: 1100 });
      l.shadow.bias = -.0004; l.shadow.normalBias = .8; l.shadow.radius = 4;
    }
  }
}

/* ---------- still renders for 2D drafts (upload slots, video frames, camera previews) ---------- */
// The FLAME demo head with the studio look, turned to each yaw in degrees (+ = the right cheek shows, as in the
// pose glyphs). Returns { yaw: dataURL } with a transparent background. Never a real person's face.
/* ---------- the hero head: FLAME, or the CC0 synthetic head (GLB) ---------- */
// Both give the pages the same thing: the nose tip, the height range, and make() for a copy that can show a nose change
// (setNose with tool values in mm and degrees) and the scan-in (setCut). Frame and units as the FLAME head: mm, y up,
// face to +z.
export function heroFromFlame(head) {
  let minY = Infinity, maxY = -Infinity; for (let i = 1; i < head.base.length; i += 3) { minY = Math.min(minY, head.base[i]); maxY = Math.max(maxY, head.base[i]); }
  const tip = V(...[0, 1, 2].map(a => head.base[3 * head.landmarks.pronasale + a]));
  return { head, tip, minY, maxY, make() {
    const m = makeHeroMesh(head), pos = m.geo.attributes.position;
    m.setNose = vals => { applyTools(head, Object.fromEntries(TOOLS.map(t => [t.id, vals[t.id] || 0])), pos.array); pos.needsUpdate = true; m.geo.computeVertexNormals(); };
    return m;
  } };
}
// The CC0 synthetic demo head (MC, 6 Dec: "MakeHuman as a GLB"): an invented adult from MakeHuman's CC0 base mesh,
// targets and assets, with its own skin texture, eyes, brows, lashes and short hair (export script next to the file).
// Its nose changes are MakeHuman's CC0 nose targets as morphs; setNose maps the tool values onto them by how far
// each morph moves the nose at 1.0 (hump down 3.3 mm, hump up 4.5 mm, tip up 4.6 mm, tip forward 5.9 mm).
export async function loadHeroGLB(url) {
  const gltf = await new GLTFLoader().loadAsync(url); gltf.scene.updateMatrixWorld(true);
  const parts = [], S = new THREE.Matrix4().makeScale(1000, 1000, 1000);
  gltf.scene.traverse(o => { if (!o.isMesh) return;
    const M = o.matrixWorld.clone().premultiply(S), L = new THREE.Matrix3().setFromMatrix4(M), geo = o.geometry.clone();
    geo.applyMatrix4(M);
    for (const a of geo.morphAttributes.position || []) a.applyMatrix3(L);
    // Normal morphs are small deltas: rotate them only (applyNormalMatrix would make each one unit length).
    const R = new THREE.Matrix3().getNormalMatrix(M).multiplyScalar(1000);
    for (const a of geo.morphAttributes.normal || []) a.applyMatrix3(R);
    parts.push({ name: o.name, geo, src: o.material, names: o.morphTargetDictionary }); });
  const headPart = parts.find(p => p.names?.humpDown !== undefined) || parts[0];
  const pa = headPart.geo.attributes.position; let tip = null, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < pa.count; i++) { const y = pa.getY(i); minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    if (Math.abs(pa.getX(i)) < 4 && (!tip || pa.getZ(i) > tip.z)) tip = V(pa.getX(i), y, pa.getZ(i)); }
  for (const p of parts) { p.geo.computeBoundingBox(); maxY = Math.max(maxY, p.geo.boundingBox.max.y); }   // the hair sits above the scalp
  const mats = new Map(), soft = new Map();
  for (const p of parts) {
    const map = p.src.map, kind = p === headPart ? 'skin' : /high-poly|eye(?!brow|lash)/i.test(p.name) ? 'eye' : 'card';
    let m;
    // Skin: a soft sheen in a warm tone stands in for the light under the skin at grazing angles, and a little more
    // specular gives the brow, nose and cheek their highlight (MC, 6 Dec: "ışık açısından makyaj").
    if (kind === 'skin') { m = heroPatch(new THREE.MeshPhysicalMaterial({ map, roughness: .48, specularIntensity: .62, envMapIntensity: .2,
      sheen: .35, sheenColor: new THREE.Color('#e8957f'), sheenRoughness: .5 }), true, { sat: 1 });
      m.shadowSide = THREE.BackSide; }   // a coarser mesh than FLAME's: front faces only, depth from the back, no shadow acne
    else if (kind === 'eye') m = heroPatch(new THREE.MeshPhysicalMaterial({ map, alphaTest: .5, roughness: .15, clearcoat: .7, clearcoatRoughness: .05, envMapIntensity: .5 }), false);   // the cornea shell is the texture's clear part
    else {
      // Hair, brow and lash cards in two passes (MC, 6 Dec: the tips looked pixelated and torn). The core is solid and
      // writes depth (alpha over .5); a second, blended pass of the same cards draws only the thin fringe under it
      // without writing depth, so the strand tips taper off instead of stepping. MSAA coverage alone gave 4 levels.
      m = heroPatch(new THREE.MeshStandardMaterial({ map, roughness: .85, alphaTest: .5, side: THREE.DoubleSide, envMapIntensity: .2 }), false);
      m.userData.card = true;
      const f = heroPatch(new THREE.MeshStandardMaterial({ map, roughness: .85, alphaTest: .02, transparent: true, depthWrite: false, side: THREE.DoubleSide, envMapIntensity: .2 }), false);
      f.customProgramCacheKey = () => 'cc0fringe'; soft.set(p, f);
    }
    if (map) map.anisotropy = 8;   // strands and pores stay crisp where the surface turns away
    m.customProgramCacheKey = () => 'cc0' + kind; mats.set(p, m);
  }
  return { tip, minY, maxY, make() {
    // Hair, brow and lash cards cast no shadow: the depth pass ignores their alpha, so they would throw solid blocks.
    const group = new THREE.Group(), meshes = parts.map(p => { const o = new THREE.Mesh(p.geo, mats.get(p)), card = !!mats.get(p).userData.card;
      o.castShadow = !card; o.receiveShadow = true; o.userData.noShadow = card; group.add(o);
      if (soft.has(p)) { const e = new THREE.Mesh(p.geo, soft.get(p)); e.renderOrder = 1; e.userData.noShadow = true; e.receiveShadow = true; group.add(e); }
      return o; });
    const headMesh = meshes[parts.indexOf(headPart)], D = headPart.names || {};
    return {
      mesh: group,
      setCut: (y, band) => { for (const m of [...mats.values(), ...soft.values()]) { m.userData.u.uCut.value = y; if (band) m.userData.u.uBand.value = band; } },
      setNose(v) {
        const inf = headMesh.morphTargetInfluences, hump = v.dorsal_hump || 0, rot = v.tip_rotation || 0, proj = v.tip_projection || 0;
        const set = (k, x) => { if (D[k] !== undefined) inf[D[k]] = Math.max(0, x); };
        set('humpDown', -hump / 3.33); set('humpUp', hump / 4.47); set('tipUp', rot * .095); set('tipForward', proj / 5.9);
      },
    };
  } };
}
// The CC0 GLB is local (outputs/design, built by export_head_glb.py); where it is missing, the FLAME head stands in.
export async function loadHero(url) {
  if (/\.glb($|\?)/.test(url)) {
    try { return await loadHeroGLB(url); } catch (e) { console.warn('CC0 head not found, showing the FLAME head', e); url = url.replace(/[^/]*\.glb.*$/, 'flame_head.json'); }
  }
  return heroFromFlame(await loadHead(url, { hair: true, detail: true }));
}

export async function renderYaws(url, yaws, { w = 360, h = 440, dist = 900, pitch = 0 } = {}) {
  const hero = await loadHero(url), { mesh } = hero.make(), head = { rig: { P: hero.tip } };
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(w, h, false);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, w / h, 50, 5000);
  const center = V(0, head.rig.P.y + 8, head.rig.P.z - 100);
  const pivot = new THREE.Group(); pivot.position.copy(center); mesh.position.copy(center).negate(); pivot.add(mesh); scene.add(pivot);
  setupStudio(renderer, scene, center);
  camera.position.set(center.x, center.y + 20, center.z + dist); camera.lookAt(center.x, center.y - 14, center.z);
  const out = {};
  // The template's neck ends in a cut that shows on turned heads. Each picture fades out below the chin, so the neck
  // runs out softly instead of ending on an edge (MC, 5 Dec).
  const fade = document.createElement('canvas'); fade.width = w; fade.height = h; const g = fade.getContext('2d');
  for (const y of yaws) {
    pivot.rotation.set(pitch * Math.PI / 180, y * Math.PI / 180, 0);
    renderer.render(scene, camera);
    g.globalCompositeOperation = 'copy'; g.drawImage(renderer.domElement, 0, 0);
    const gr = g.createLinearGradient(0, h * .7, 0, h * .94); gr.addColorStop(0, '#000'); gr.addColorStop(1, 'rgba(0, 0, 0, 0)');
    g.globalCompositeOperation = 'destination-in'; g.fillStyle = gr; g.fillRect(0, 0, w, h);
    out[y] = fade.toDataURL('image/png');
  }
  renderer.dispose();
  return out;
}

/* ---------- a finished job's head (live prototype, MC 5 Dec) ---------- */
// The job's head.glb (FLAME topology, metres) with the drafts' look: its colours and regions come from the design
// head, matched point by point after scaling the two onto each other by their landmarks. The glb's vertex order is
// not FLAME's, so index masks cannot be reused. Tools come from the job's tools.json; a tool it does not list
// (today: all of them, the ML stage is a stub) gets the drafts' hand-made stand-in, built from the job's landmarks.
export async function loadJobHead(jobId, designUrl) {
  const base = `/api/v1/jobs/${jobId}/files/`;
  const get = async name => { const r = await fetch(base + name); if (!r.ok) throw new Error(name + ' ' + r.status); return r.json(); };
  const [gltf, lm, toolsJ, design] = await Promise.all([new GLTFLoader().loadAsync(base + 'head.glb'), get('landmarks.json'), get('tools.json'), loadHead(designUrl)]);
  let src = null; gltf.scene.traverse(o => { if (o.isMesh && !src) src = o.geometry; });
  const n = src.attributes.position.count, pos = new Float32Array(3 * n), pm = src.attributes.position.array;
  const L = lm.points, mid = (L.nasion.position[0] + L.pronasale.position[0] + L.subnasale.position[0]) / 3;
  for (let i = 0; i < n; i++) { pos[3 * i] = pm[3 * i] * 1000 - mid; pos[3 * i + 1] = pm[3 * i + 1] * 1000; pos[3 * i + 2] = pm[3 * i + 2] * 1000; }   // midline on x = 0
  const at = (p, i) => V(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
  // Scale and move the design head onto the job head through the landmarks both have.
  const names = Object.keys(L).filter(k => k in design.landmarks);
  const dp = names.map(k => at(design.base, design.landmarks[k])), jp = names.map(k => at(pos, L[k].index));
  const cd = dp.reduce((a, v) => a.add(v), V(0, 0, 0)).multiplyScalar(1 / dp.length), cj = jp.reduce((a, v) => a.add(v), V(0, 0, 0)).multiplyScalar(1 / jp.length);
  const sc = Math.sqrt(jp.reduce((a, v) => a + v.distanceToSquared(cj), 0) / dp.reduce((a, v) => a + v.distanceToSquared(cd), 0));
  const toJob = v => v.clone().sub(cd).multiplyScalar(sc).add(cj);
  // Nearest design point for each job vertex (spatial hash, 4 mm cells).
  const dn = design.base.length / 3, dpos = new Float32Array(3 * dn), CELL = 4, grid = new Map(), key = (x, y, z) => `${x},${y},${z}`;
  for (let j = 0; j < dn; j++) {
    const v = toJob(at(design.base, j)); dpos[3 * j] = v.x; dpos[3 * j + 1] = v.y; dpos[3 * j + 2] = v.z;
    const k = key(Math.floor(v.x / CELL), Math.floor(v.y / CELL), Math.floor(v.z / CELL)); (grid.get(k) || grid.set(k, []).get(k)).push(j);
  }
  const nearest = (x, y, z) => {
    const gx = Math.floor(x / CELL), gy = Math.floor(y / CELL), gz = Math.floor(z / CELL);
    for (let r = 0; r < 12; r++) {
      let best = -1, bd = Infinity;
      for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) for (let c = -r; c <= r; c++) {
        if (Math.max(Math.abs(a), Math.abs(b), Math.abs(c)) !== r) continue;
        for (const j of grid.get(key(gx + a, gy + b, gz + c)) || []) { const d = (dpos[3 * j] - x) ** 2 + (dpos[3 * j + 1] - y) ** 2 + (dpos[3 * j + 2] - z) ** 2; if (d < bd) { bd = d; best = j; } }
      }
      if (best >= 0) return best;
    }
    return 0;
  };
  const near = new Int32Array(n); for (let i = 0; i < n; i++) near[i] = nearest(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  const color = new Float32Array(3 * n); for (let i = 0; i < n; i++) color.set(design.color.subarray(3 * near[i], 3 * near[i] + 3), 3 * i);
  // The job mesh is 16 times coarser than the design one: two passes of neighbour averaging keep thin painted lines
  // (lip line, brows) from turning into hard blotches.
  { const nb = Array.from({ length: n }, () => new Set()), f = src.index.array;
    for (let k = 0; k < f.length; k += 3) for (let e = 0; e < 3; e++) { nb[f[k + e]].add(f[k + (e + 1) % 3]); nb[f[k + (e + 1) % 3]].add(f[k + e]); }
    for (let it = 0; it < 2; it++) { const c0 = color.slice(); for (let i = 0; i < n; i++) { let r = c0[3 * i], g = c0[3 * i + 1], bl = c0[3 * i + 2], m = 1;
      for (const j of nb[i]) { r += c0[3 * j]; g += c0[3 * j + 1]; bl += c0[3 * j + 2]; m++; } color[3 * i] = r / m; color[3 * i + 1] = g / m; color[3 * i + 2] = bl / m; } } }
  const masks = {};
  for (const [k, idx] of Object.entries(design.masks)) { const inD = new Uint8Array(dn); for (const j of idx) inD[j] = 1; masks[k] = []; for (let i = 0; i < n; i++) if (inD[near[i]]) masks[k].push(i); }
  // Eyeball faces last, as loadHead does (material group 1).
  const f0 = Array.from(src.index.array), eye = new Uint8Array(n); for (const i of [...masks.left_eyeball, ...masks.right_eyeball]) eye[i] = 1;
  const skinF = [], eyeF = []; for (let k = 0; k < f0.length; k += 3) (eye[f0[k]] && eye[f0[k + 1]] && eye[f0[k + 2]] ? eyeF : skinF).push(f0[k], f0[k + 1], f0[k + 2]);
  const faces = skinF.concat(eyeF);
  const { rig, weights } = buildRig(pos, masks, faces, { P: at(pos, L.pronasale.index), N: at(pos, L.nasion.index), Sn: at(pos, L.subnasale.index) });
  // Landmarks by index from the job; columella_tip (for the nasolabial angle) is not in landmarks.json: take the
  // job vertex nearest to the design head's one.
  const landmarks = Object.fromEntries(Object.entries(L).map(([k, v]) => [k, v.index]));
  const ct = toJob(at(design.base, design.landmarks.columella_tip));
  let bi = 0, bd = Infinity; for (let i = 0; i < n; i++) { const d = at(pos, i).distanceToSquared(ct); if (d < bd) { bd = d; bi = i; } }
  landmarks.columella_tip = bi;
  // Tools the ML did provide replace the stand-ins: indices, weights and vectors (displace) or pivot and axis (rotate).
  for (const t of toolsJ.tools || []) {
    if (!rig.tools[t.id]) continue;
    const full = new Float32Array(n); t.indices.forEach((i, k) => { full[i] = t.weights[k]; });
    const cross = []; for (let f = 0; f < faces.length; f += 3) { const a = full[faces[f]] > .2, b = full[faces[f + 1]] > .2, c = full[faces[f + 2]] > .2; if (a !== b || b !== c) cross.push(f); }
    weights[t.id] = { idx: t.indices, w: t.weights, full, cross };
    rig.tools[t.id].move = t.kind === 'rotate' ? { pivot: V(t.pivot[0] - mid, t.pivot[1], t.pivot[2]), axis: V(...t.axis).normalize() } : { vectors: t.vectors };
  }
  const nose = new Uint8Array(n); for (const i of masks.nose) nose[i] = 1;
  // The ML texture (2048 px, baked from the photos) when the job has one; a tiny placeholder PNG does not count.
  let texture = null, uv = null; gltf.scene.traverse(o => { if (o.isMesh && !texture && o.material?.map?.image?.width > 256) texture = o.material.map; });
  if (texture && src.attributes.uv) { uv = src.attributes.uv.array; texture.anisotropy = 8; } else texture = null;
  return { texture, uv, base: pos, faces, skinCount: skinF.length, eyeCount: eyeF.length, color, rig, weights, masks, landmarks, nose, live: { jobId, mlTools: (toolsJ.tools || []).map(t => t.id) } };
}
