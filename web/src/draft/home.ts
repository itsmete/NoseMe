// The home page: web/design/drafts/home.html, MC's approved draft, in the app. BODY is the draft's <body> markup as
// written there; copy() and hero() are its two module scripts, turned into TypeScript with their logic unchanged. The
// app's parts: the strings come from the draft's own strings.tr.json (imported, not fetched), the head from the API's
// CC0 demo head, and the two "Başla" links and the brand open the app's screens instead of the draft files.
/* eslint-disable */
// @ts-nocheck: the draft's code as written; its types are the draft's, checked by the draft review, not here.
import * as THREE from "three";
import { TOOLS, loadHero, setupStudio, renderYaws } from "./head3d.js";
import { chrome, deletedToast } from "./chrome";
import { mountDraft } from "./page";
import S from "./strings.tr.json";

const DEMO_HEAD = "/api/v1/demo/head.glb";
const BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <span style="flex:1"></span>
  <a class="link" href="#how" id="l-how"></a>
</header>

<main>
  <section class="hero">
    <div class="copy">
      <h1 class="display" id="title"></h1>
      <p class="lead rise" style="--i:0" id="lead"></p>
      <div class="acts rise" style="--i:1">
        <a class="btn btn-cta" href="upload.html">
          <span class="go" aria-hidden="true"><svg viewBox="0 0 18 18"><path d="M3 9h11M10 4.5L14.5 9 10 13.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
          <span class="label" id="start"></span></a>
      </div>
      <ul class="facts rise" style="--i:2" id="facts"></ul>
    </div>
    <div class="stage3d" id="stage" aria-hidden="true">
      <div class="curtain" id="curtain"></div>
    </div>
  </section>

  <section class="how" id="how" aria-labelledby="how-title">
    <div class="how-head"><p class="kicker" id="how-kicker"></p><h2 class="display" id="how-title" style="margin:0;font-size:48px;line-height:52px;letter-spacing:-1.6px"></h2></div>
    <ol class="walk" id="walk"></ol>
  </section>

  <section class="closing">
    <h2 id="closing"></h2>
    <a class="btn btn-cta" href="upload.html">
      <span class="go" aria-hidden="true"><svg viewBox="0 0 18 18"><path d="M3 9h11M10 4.5L14.5 9 10 13.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
      <span class="label" id="start2"></span></a>
  </section>
</main>`;

/** Shows the home page; `begin` is Başla, `home` the brand. Returns the cleanup. */
export function homePage(begin: () => void, opts: { deleted?: boolean } = {}): () => void {
  const m = mountDraft("home");
  const tpl = document.createElement("template");
  tpl.innerHTML = BODY;
  m.add(...tpl.content.childNodes);
  const bar = document.querySelector<HTMLElement>(".topbar")!;
  chrome(bar);
  // The draft's links to its sibling files open the app's screens here (MC, 6 Dec: normal addresses).
  for (const a of document.querySelectorAll<HTMLAnchorElement>('a[href="upload.html"]')) { a.href = "/fotograflar"; a.onclick = (e) => { e.preventDefault(); begin(); }; }
  for (const a of document.querySelectorAll<HTMLAnchorElement>('a[href="home.html"]')) a.href = "/";
  if (opts.deleted) deletedToast();
  copy();
  const stop = { on: true, free: [] as (() => void)[] };
  // No WebGL: the hero stays empty and the copy shows; never an uncaught error (main-orchestrator, 6 Dec).
  hero(stop).catch((e) => console.warn("home: the 3D hero could not start", e));
  return () => { stop.on = false; stop.free.forEach((f) => f()); m.done(); };
}

function copy() {
// Copy first, in its own script: it must not wait for Three.js to arrive from the CDN.
const $ = s => document.querySelector(s), H = S.home;

/* ---------- copy ---------- */
$('#lead').textContent = H.lead;
// Two tones: the first clause in ink, the rest a step lighter.
const cut = H.title.indexOf(',') + 1;
$('#title').innerHTML = H.title.split(' ').map((w, i, a) => `<span class="w${a.slice(0, i + 1).join(' ').length > cut ? ' soft' : ''}"><span style="--i:${i}">${w}</span></span>`).join(' ');
$('#facts').innerHTML = H.facts.map(f => `<li><b>${f.value}</b><span>${f.label}</span></li>`).join('');
$('#start').textContent = H.start; $('#l-how').textContent = H.how;
$('#how-kicker').textContent = H.how; $('#how-title').textContent = H.howTitle;
$('#walk').innerHTML = H.steps.map((s, i) => `<li><div class="txt"><span class="step">${i + 1} / ${H.steps.length}</span><h3>${s.title}</h3>
  <p class="body mid">${s.text}</p></div>
  <div class="vis" id="vis-${i}"><span class="wait"></span></div></li>`).join('');
$('#closing').textContent = H.closing; $('#start2').textContent = H.start;
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: .2 });
document.querySelectorAll('.walk > li').forEach(li => io.observe(li));
}

async function hero(stop) {
// A frame asked for before home was left never runs: its elements are gone (main-orchestrator, 6 Dec).
const requestAnimationFrame = (f) => (stop.on ? window.requestAnimationFrame((t) => { if (stop.on) f(t); }) : 0);
const setTimeout = (f, ms) => window.setTimeout(() => { if (stop.on) f(); }, ms);
const $ = s => document.querySelector(s);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- hero head ---------- */
const host = $('#stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
host.prepend(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(17, 1, 50, 5000);
// The figure is the CC0 synthetic head (MC, 6 Dec: realistic, not FLAME): its own skin, eyes, brows and hair, and
// MakeHuman's nose morphs for the change. ?head=…flame_head.json still shows the FLAME head.
const url = DEMO_HEAD;
const hero = await loadHero(url);

// Two heads in the same place: the face as it is, and with the demo change. The curtain shows one on each side.
const DEMO = { dorsal_hump: -3.4, tip_rotation: 8, tip_projection: 1 };
const before = hero.make(), after = hero.make(); after.setNose(DEMO);
const shadows = on => { for (const m of [before.mesh, after.mesh]) m.traverse(o => { o.castShadow = on && !o.userData.noShadow; }); };
let shadowsOn = false;
const setCut = (y, band) => { before.setCut(y, band); after.setCut(y, band); };

// Shop-window pose: three quarters, the nose line against the light background. No turning.
const center = new THREE.Vector3(0, hero.tip.y + 8, hero.tip.z - 100);
const pivot = new THREE.Group(); pivot.position.copy(center); scene.add(pivot);
for (const m of [before.mesh, after.mesh]) { m.position.copy(center).negate(); pivot.add(m); }
pivot.rotation.set(.02, -1.12, 0);
setupStudio(renderer, scene, center);
const key = scene.children.find(o => o.isDirectionalLight && o.castShadow), keyHome = key.position.clone();
camera.position.set(center.x, center.y + 40, center.z + 1340); camera.lookAt(center.x, center.y - 4, center.z);
const { minY, maxY } = hero;

// Screen x of the nose tip and of the back of the head: the curtain sweeps between them.
const tipW = hero.tip.clone(), span = [0, 1];
let W = 1, H = 1;
function resize() {
  const r = host.getBoundingClientRect(); W = r.width; H = r.height;
  renderer.setSize(W, H, false); camera.aspect = W / H; camera.updateProjectionMatrix();
  pivot.updateMatrixWorld(true);
  const tip = before.mesh.localToWorld(tipW.clone()).project(camera).x, mid = center.clone().project(camera).x;
  const tx = (tip + 1) / 2 * W, mx = (mid + 1) / 2 * W, dir = Math.sign(tx - mx) || -1;
  [span[0], span[1]] = [tx + dir * 30, tx + (mx - tx) * .5].sort((p, q) => p - q);   // a little past the nose tip, to the cheek
}
new ResizeObserver(resize).observe(host); resize();

// The curtain: an eased sweep with holds (after, then before). It runs by itself; nothing to drag.
const ease = t => t * t * (3 - 2 * t);
function sweep(t) {
  const p = (t % 9) / 9;
  if (p < .18) return 1; if (p < .42) return 1 - ease((p - .18) / .24);
  if (p < .62) return 0; if (p < .86) return ease((p - .62) / .24); return 1;
}

// Loading (MC, 6 Dec: like the model screen, without as many effects or as thick an atmosphere): first the head as a
// net of fine lines, the processing screen's contour grid, a light band running down it and two thin rings turning
// round it; then the skin builds from the top down, taking the net's place line by line, and the rings fade.
// Runs on wall time from the moment the head is ready: a slow machine or a hidden tab skips ahead to the finished head.
const NET = still ? 0 : 1800, REVEAL = still ? 0 : 1800;   // slower, so each part eases (MC, 6 Dec: smoother)
const AT = null;   // the draft's review hook (?at=ms) is not in the app (MC, 6 Dec: nothing draft-only)
const isDark = () => document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
const NU = { uA: { value: 0 }, uT: { value: 0 }, uScan: { value: -1 }, uCut: { value: 1e4 }, uLo: { value: minY }, uHi: { value: maxY }, uC: { value: center }, uDark: { value: 0 } };
// The net is the skin part only (the one with the nose morphs; FLAME has one mesh): hair cards as a net would read as noise.
let skinPart = null; before.mesh.traverse(o => { if (o.isMesh && (o.geometry.morphAttributes.position?.length || !skinPart)) skinPart = o; });
const net = new THREE.Mesh(skinPart.geometry, new THREE.ShaderMaterial({ uniforms: NU, transparent: true, depthWrite: false,
  vertexShader: `varying vec3 vL, vN; varying float vRim;
    void main() { vec4 mv = modelViewMatrix * vec4(position, 1.); vec3 n = normalize(normalMatrix * normal);
      vRim = 1. - abs(dot(n, normalize(-mv.xyz))); vL = position; vN = n; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform float uA, uT, uScan, uCut, uLo, uHi, uDark; uniform vec3 uC; varying vec3 vL, vN; varying float vRim;
    float grid(float v) { float w = fwidth(v); return 1. - smoothstep(0., w * 1.15, abs(fract(v - .5) - .5)); }
    void main() {
      if (vL.y > uCut) discard;                                         // the skin has taken this part
      vec3 p = vL - uC;
      float line = max(grid(p.y / 5.5), grid(atan(p.x, p.z) / (6.2831853 / 64.)) * smoothstep(.98, .8, abs(p.y) / 130.));
      float wave = .6 + .4 * sin(dot(p, vec3(.026, .05, .018)) - uT * 1.1);
      float y = (vL.y - uLo) / (uHi - uLo), scan = exp(-pow((y - uScan) / .03, 2.));
      float key = clamp(dot(vN, normalize(vec3(-.75, .45, .45))) * .6 + .45, 0., 1.);
      vec3 lav = mix(vec3(.46, .53, .66), vec3(.66, .72, .84), uDark), ink = mix(vec3(.11, .11, .12), vec3(.93, .93, .92), uDark);
      vec3 base = mix(mix(vec3(.66, .67, .71), vec3(.97, .97, .96), key), mix(vec3(.16, .16, .18), vec3(.32, .33, .37), key), uDark);
      float aBase = (.22 + .18 * (1. - key)) + .25 * pow(vRim, 3.);
      float aLine = line * clamp(wave + scan * .8, 0., 1.) * .85;
      vec3 col = mix(base, mix(lav, ink, scan * .6), aLine / max(aLine + aBase * (1. - aLine), 1e-3));
      gl_FragColor = vec4(col, clamp(aBase + aLine, 0., 1.) * uA);
    }` }));
// A depth pass first, so the net shows only its outer surface (not the inside of the mouth or the back of the head).
const netDepth = new THREE.Mesh(skinPart.geometry, new THREE.MeshBasicMaterial({ colorWrite: false }));
netDepth.renderOrder = -1; net.renderOrder = 0; net.material.depthFunc = THREE.LessEqualDepth;
for (const m of [netDepth, net]) { m.position.copy(before.mesh.position); pivot.add(m); }
// Strands and motes round the head, as on the model screen (MC, 6 Dec: plain rings looked put on; "yükleniyordakine
// benzeyebilir"): bundles of thin lines that swell slowly, a bright arc running along each, fine dots carried with them.
// Fewer than there: four bundles and a light dusting of dots. All in the shaders from one time uniform.
const R = (maxY - minY) * .42;
const SU = { uT: NU.uT, uF: { value: 0 }, uLav: { value: new THREE.Color() }, uInk: { value: new THREE.Color() } };
function bundle(r, tilt, spin, run, alpha, phase, count = 5) {
  const N = 200, pos = [], u = [], k = [];
  for (let s2 = 0; s2 < count; s2++) for (let i = 0; i < N; i++) for (const e of [i, i + 1]) { pos.push(0, 0, 0); u.push(e / N); k.push(count > 1 ? s2 / (count - 1) * 2 - 1 : 0); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('aU', new THREE.Float32BufferAttribute(u, 1)); g.setAttribute('aK', new THREE.Float32BufferAttribute(k, 1));
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
    uniforms: { ...SU, uA: { value: alpha }, uS: { value: run }, uP: { value: phase }, uR: { value: r } },
    vertexShader: `attribute float aU, aK; uniform float uT, uP, uR; varying float vU, vF, vK;
      void main() { float a = aU * 6.2831853, w = uT;
        float rr = uR * (1. + .022 * sin(3. * a + w * .8 + uP * 6.) + .012 * sin(2. * a - w * .6 + aK * 1.3)) + aK * 2.2;
        float yy = uR * .035 * sin(2. * a - w * .7 + uP * 4. + aK * .5);
        vec4 mv = modelViewMatrix * vec4(cos(a) * rr, yy, sin(a) * rr, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
        vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vU = aU; vK = aK; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uT, uA, uS, uP, uF; uniform vec3 uLav, uInk; varying float vU, vF, vK;
      void main() { float h = fract(vU - uT * uS + uP + vK * .025), arc = smoothstep(.0, .28, h) * (1. - smoothstep(.28, .32, h));
        gl_FragColor = vec4(mix(uLav, uInk, arc * .75), uF * min(1., uA * (.35 + .65 * vF) * (.55 + .45 * arc) * (1. - .35 * abs(vK)))); }` });
  const grp = new THREE.Group(); grp.rotation.set(tilt[0], 0, tilt[1]); grp.add(new THREE.LineSegments(g, m)); grp.userData.spin = spin; return grp;
}
const rings = [bundle(R * 1.16, [.16, .08], .62, .22, .8, 0), bundle(R * 1.32, [-.3, -.2], -.48, .17, .7, .5),
  bundle(R * 1.46, [.42, -.36], .4, .15, .55, .7, 4), bundle(R * 1.24, [-.9, .5], -.66, .25, .5, .35, 4)];
rings[0].position.y = 10; rings[1].position.y = -6; rings[2].position.y = 4;
const PN = 260, pa = [], pr = [], py = [], ps = [], pz = [], ph = [];
for (let i = 0; i < PN; i++) { pa.push(Math.random() * 6.283); pr.push(1.05 + Math.random() * .6); py.push((Math.random() * 2 - 1) * R * .95);
  ps.push(.35 + Math.random() * .9); pz.push(1.6 + Math.random() * 2.4); ph.push(Math.random()); }
const pg = new THREE.BufferGeometry();
pg.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * PN), 3));
for (const [name, arr] of [['aA', pa], ['aR', pr], ['aY', py], ['aS', ps], ['aZ', pz], ['aP', ph]]) pg.setAttribute(name, new THREE.Float32BufferAttribute(arr, 1));
const motes = new THREE.Points(pg, new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
  uniforms: { ...SU, uR: { value: R }, uPx: { value: Math.min(devicePixelRatio, 2) } },
  vertexShader: `attribute float aA, aR, aY, aS, aZ, aP; uniform float uT, uR, uPx; varying float vF, vTw;
    void main() { float a = aA + uT * aS * .8, r = uR * aR * (1. + .02 * sin(a * 3. + uT * .9 + aP * 6.3));
      float y = aY + 3.5 * sin(uT * .8 + aP * 6.3);
      vec4 mv = modelViewMatrix * vec4(cos(a) * r, y, sin(a) * r, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
      vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vTw = .45 + .55 * sin(uT * 3.3 + aP * 40.);
      gl_PointSize = aZ * uPx * (.7 + .5 * vF); gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform float uF; uniform vec3 uLav, uInk; varying float vF, vTw;
    void main() { float d = length(gl_PointCoord - .5); if (d > .5) discard;
      gl_FragColor = vec4(mix(uLav, uInk, .35 * vF), .75 * uF * (1. - smoothstep(.3, .5, d)) * (.4 + .6 * vF) * vTw); }` }));
motes.rotation.set(.12, 0, .06);
pivot.add(...rings, motes);
const smooth = (a, b, v) => { const k = Math.min(1, Math.max(0, (v - a) / (b - a))); return k * k * (3 - 2 * k); };
let t0 = performance.now(), visible = true, last = 0, x = null, settled = false;
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(host);
shadows(false);
renderer.autoClear = false;
function draw(mesh, x0, x1) {
  before.mesh.visible = mesh === before.mesh; after.mesh.visible = mesh === after.mesh;
  renderer.setScissor(x0, 0, Math.max(0, x1 - x0), H); renderer.clear(); renderer.render(scene, camera);
}
function frame(now) {
  requestAnimationFrame(frame);
  if (!visible || document.hidden || now - last < (settled ? 33 : 15)) return;   // 60 fps while it forms, 30 after
  const dt = Math.min(.1, (now - last) / 1000); last = now;
  const e = AT ?? performance.now() - t0, r = REVEAL ? Math.min(1, Math.max(0, e - NET) / REVEAL) : 1;
  if (e < NET) { setCut(maxY + 60); NU.uCut.value = 1e4; }   // the net alone: no skin yet, not even its top band
  else if (r < 1) { const cut = maxY + 4 - (maxY - minY + 24) * (1 - Math.pow(1 - r, 2.2)); setCut(cut, 18); NU.uCut.value = cut + 2; }
  else if (!shadowsOn) { setCut(-1e4); shadows(shadowsOn = true); $('#curtain').classList.add('on'); }
  // The net, strands and dots: in over 0.6 s, a light band down the net, all eased out with the end of the reveal.
  // Meanwhile the head turns a little into its pose, so the forming reads as one slow move.
  const inA = smooth(0, 600, e), outA = 1 - smooth(NET + REVEAL * .5, NET + REVEAL, e), dk = isDark();
  NU.uA.value = inA * outA; NU.uT.value = e / 1000 * 1.4; NU.uDark.value = dk ? 1 : 0;
  NU.uScan.value = e < NET ? 1.05 - 1.15 * smooth(0, NET, e) : -1;
  SU.uF.value = inA * (1 - smooth(NET - 200, NET + REVEAL * .45, e));   // gone before the skin reaches the face
  SU.uLav.value.setRGB(...(dk ? [.62, .68, .8] : [.3, .36, .52])); SU.uInk.value.setRGB(...(dk ? [.93, .93, .92] : [.11, .11, .12]));
  const busy = NU.uA.value > .001 || SU.uF.value > .001;
  net.visible = netDepth.visible = NU.uA.value > .001; motes.visible = SU.uF.value > .001;
  for (const g of rings) { g.visible = motes.visible; if (!still) g.rotation.y += dt * g.userData.spin; }
  const turn = 1 - smooth(0, NET + REVEAL, e);
  pivot.rotation.set(.02 - .03 * turn, -1.12 + .32 * turn, 0);
  if (!busy && !settled) { settled = true; resize(); }
  const t = still ? 0 : Math.max(0, e - NET - REVEAL) / 1000;
  // Light, not the head, moves: the key drifts a little, so the skin and the nose line catch it slowly.
  key.position.copy(keyHome).applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.sin(t * .35) * .16);
  // Before the scan ends the whole head is the "before" face; then the curtain takes over.
  x = r < 1 ? W : still ? (span[0] + span[1]) / 2 : span[0] + (span[1] - span[0]) * sweep(t);
  $('#curtain').style.setProperty('--x', x + 'px');
  renderer.setScissorTest(true);
  draw(before.mesh, 0, x); draw(after.mesh, x, W);
  renderer.setScissorTest(false);
}
requestAnimationFrame(frame);

/* ---------- how it works: pictures of the steps, drawn once from the same head after the hero is running ---------- */
const OK = '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 6.3l2.2 2.2L9.5 3.8"/></svg>';
const RING = '<svg viewBox="0 0 12 12"><circle cx="6" cy="6" r="4.4" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';
const DISC = '<svg viewBox="0 0 12 12"><circle cx="6" cy="6" r="5" fill="currentColor"/></svg>';
setTimeout(() => renderYaws(url, [0, 45, -45, 30, 90], { w: 480, h: 600 }).then(I => {
  const H = S.home, tags = H.steps[0].tags;
  $('#vis-0').innerHTML = `<div class="prints">${[[0, tags[0]], [45, tags[1]], [-45, tags[2]]].map(([y, t]) => `<div class="print"><img src="${I[y]}" alt=""><span>${OK}${t}</span></div>`).join('')}</div>`;
  $('#vis-1').innerHTML = `<div class="mesh"><img src="${I[30]}" alt=""><img class="g" src="${I[30]}" alt=""><i style="--m:url(${I[30]})"></i><b></b></div>`;
  liveEdit($('#vis-2'));
}).catch(e => console.warn('how-it-works pictures not drawn', e)), 1200);

/* ---------- step 3, live: the dorsal hump slider moves the nose on the profile (MC, 5 Dec) ---------- */
// Its own small renderer draws only when the value changes, so it costs nothing while the page sits still.
const mm = v => `${v < 0 ? '−' : v > 0 ? '+' : ''}${Math.abs(v).toFixed(1).replace('.', ',')} mm`;
function liveEdit(box) {
  const T = TOOLS.find(t => t.id === 'dorsal_hump'), W = 480, Hh = 600;
  box.innerHTML = `<div class="edit"><canvas width="${W}" height="${Hh}" aria-hidden="true"></canvas>
    <div class="chips" role="group"><button type="button" data-ba="0" aria-pressed="false"></button><button type="button" data-ba="1" aria-pressed="true"></button></div>
    <div class="row hint"><div><span>${S.home.demoTool}</span><b></b></div>
      <input type="range" min="${T.min}" max="${T.max}" step="${T.step}" value="-2" aria-label="${S.home.demoTool}"></div></div>`;
  const cv = box.querySelector('canvas'), input = box.querySelector('input'), out = box.querySelector('b'), chips = [...box.querySelectorAll('[data-ba]')];
  const r = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true }); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.setSize(W, Hh, false);
  const sc = new THREE.Scene(), cam = new THREE.PerspectiveCamera(20, W / Hh, 50, 5000), m = hero.make(); m.setCut(-1e4);
  const pv = new THREE.Group(); pv.position.copy(center); pv.rotation.y = Math.PI / 2; m.mesh.position.copy(center).negate(); pv.add(m.mesh); sc.add(pv);
  setupStudio(r, sc, center);
  cam.position.set(center.x, center.y + 20, center.z + 900); cam.lookAt(center.x, center.y - 14, center.z);
  const zero = (0 - T.min) / (T.max - T.min) * 100;
  let showAfter = true, queued = false;
  const draw = () => {
    queued = false; const v = +input.value, p = (v - T.min) / (T.max - T.min) * 100;
    m.setNose({ dorsal_hump: showAfter ? v : 0 }); r.render(sc, cam);
    out.textContent = mm(showAfter ? v : 0); input.setAttribute('aria-valuetext', mm(v));
    input.style.setProperty('--fill', `linear-gradient(90deg, transparent ${Math.min(p, zero)}%, var(--ink) ${Math.min(p, zero)}%, var(--ink) ${Math.max(p, zero)}%, transparent ${Math.max(p, zero)}%)`);
    chips.forEach((c, i) => { const on = !!i === showAfter; c.setAttribute('aria-pressed', on); c.innerHTML = (on ? DISC : RING) + (i ? S.compare.after : S.compare.before); });
  };
  const ask = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
  input.addEventListener('input', () => { input.closest('.row').classList.remove('hint'); showAfter = true; ask(); });
  chips.forEach(c => c.addEventListener('click', () => { showAfter = c.dataset.ba === '1'; draw(); }));
  draw();
}
stop.free.push(() => { renderer.dispose(); renderer.forceContextLoss(); });
}
