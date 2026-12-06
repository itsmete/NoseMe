// The model screen: web/design/drafts/processing.html, MC's approved draft, in the app. BODY is the draft's <body>
// markup as written there; job() and head() are its two module scripts with their logic unchanged. The app's parts:
// the job is polled by poll.ts and opens the editor through main.ts, the strings are imported, and the forming head is
// the CC0 demo head (GET /api/v1/demo/head.glb) with forming.ts's region weights, because the draft's FLAME design
// file must never ship.
// @ts-nocheck: the draft's code as written.
/* eslint-disable */
import * as THREE from "three";
import { api } from "../api";
import { DEMO_GLB, loadDemoHead } from "../demo-head";
import { formingWeights } from "../forming";
import { pollJob } from "../poll";
import { retryJob, type ProgressCtx } from "../progress";
import { startOutcome } from "../start";
import { chrome, nav, openDelete } from "./chrome";
import { mountDraft } from "./page";
import S from "./strings.tr.json";

const BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <ol class="steps" id="steps"></ol>
  <button class="link del" id="delete"></button>
</header>
<main class="page" id="page">
  <figure class="stage" id="stage" aria-hidden="true" style="margin:0"><canvas id="net"></canvas></figure>
  <section class="info">
    <h1 class="h1" id="title" style="margin:0"></h1>
    <p class="lead" id="message" aria-live="polite"></p>
    <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" id="bar"><i></i></div>
    <section class="result" id="result" hidden></section>
  </section>
</main>`;

export interface ProcessingCtx extends ProgressCtx { wipe(): void; go: (href: string) => void; restartAll(): void }

export function processingPage(ctx: ProcessingCtx): () => void {
  const m = mountDraft("processing");
  const tpl = document.createElement("template");
  tpl.innerHTML = BODY;
  m.add(...tpl.content.childNodes);
  for (const a of document.querySelectorAll<HTMLAnchorElement>('a[href="home.html"]')) a.href = "/";
  const stop = { on: true, free: [] as (() => void)[] };
  window.__opening = false; window.__job = undefined;
  job(ctx, stop);
  const bar = document.querySelector<HTMLElement>(".topbar")!;
  nav(bar, { photos: "/fotograflar" }, ctx.go, ctx.restartAll);
  chrome(bar);
  void head(stop).catch(() => document.getElementById("stage")?.remove()); // no demo head or no WebGL: the title and the bar stay
  return () => { stop.on = false; stop.free.forEach((f) => f()); m.done(); };
}

function job(ctx, stop) {
const $ = s => document.querySelector(s);
const fill = (t, p) => t.replace(/\{(\w+)\}/g, (_, k) => p[k]);
const DIAMOND = '<svg viewBox="0 0 16 16"><path d="M8 1.8l6.2 6.2L8 14.2 1.8 8z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>';

$('#steps').innerHTML = Object.entries(S.app.steps).map(([k, v], i) =>
  `<li class="${k === 'photos' ? 'done' : ''}" ${k === 'model' ? 'aria-current="step"' : ''}><span class="num">${i + 1}</span><span class="step-name">${v}</span></li>`).join('');
$('#delete').textContent = S.app.deleteData;
$('#delete').onclick = () => openDelete($('#delete'), ctx.wipe);   // in place, as in the app (sheets.js)

function render(j) {
  $('#page').className = 'page ' + j.status;
  $('#title').textContent = j.status === 'done' ? S.processing.done.replace(/\.$/, '') : j.status === 'failed' ? S.processing.failed : S.processing.title;
  $('#bar i').style.width = (j.progress * 100) + '%';
  $('#bar').setAttribute('aria-valuenow', Math.round(j.progress * 100));
  $('#message').textContent = j.status === 'queued' ? fill('Sırada bekliyor. Sıranız: {n}.', { n: j.queue_position }) : j.status === 'running' ? S.processing.keepOpen
    : j.status === 'done' ? S.handoff.opening : '';
  const r = $('#result');
  // Done: no button (MC, 5 Dec). The head settles, then the editor opens by itself. ?stay keeps the page for review.
  if (j.status === 'done') { r.hidden = true; if (!window.__opening) {
    window.__opening = true; setTimeout(() => { ctx.done(j); }, 1400); } }
  else if (j.status === 'failed') { r.hidden = false; r.innerHTML = `<p class="msg">${DIAMOND}${j.error.message}</p>
      <div class="acts"><a class="btn" href="upload.html">${S.processing.backToPhotos}</a><button class="btn btn-primary" id="retry">${S.processing.retry}</button></div>`; }
  else r.hidden = true;
  window.__job = j;   // the stage below reads it
  return j.status === 'queued' || j.status === 'running';
}
/* The app's polling (poll.ts) in place of the draft's live.js loop; "Tekrar dene" starts a new job of the same capture. */
stop.free.push(pollJob({ job: ctx.job, pollMs: ctx.pollMs, getJob: api.getJob, back: ctx.back,
  done: (j) => { render(j); }, failed: (j) => { render(j); }, update(next, error) { render(error ? { ...next, status: next.status } : next); if (error) $('#message').textContent = error; } }));
render(ctx.job);
document.addEventListener('click', onClick);
stop.free.push(() => document.removeEventListener('click', onClick));
function onClick(e) {
  const a = e.target.closest?.('a[href="upload.html"]');
  if (a && $('#result')?.contains(a)) { e.preventDefault(); ctx.back(''); return; }
  if (e.target.id !== 'retry') return;
  e.target.disabled = true;
  void retryJob({ start: () => startOutcome(ctx.job.capture_id, api), closed: () => !stop.on, restart: ctx.restart, gone: () => ctx.back(S.states.notFound.title),
    showError: (m) => { e.target.disabled = false; $('#message').textContent = m; } });
}
}

async function head(stop) {
// The forming head: a generic face silhouette (the FLAME mean shape, never the person) with a fine scan grid on its
// skin, and thin orbit rings turning around it. The grid is drawn in the shader: contour lines across the head and
// lines around it, crisp at any size. Its strength differs by region (face strong, back of the head faint) and a
// slow light wave runs through it. As the job progresses the grid turns from cool grey to ink, from the nose out.
// Design placeholder: the product would ship this silhouette as a small bundled asset, not the 6 MB design file.
const stage = document.getElementById('stage'), canvas = document.getElementById('net');
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const skinGeo = (await loadDemoHead(DEMO_GLB)).skin;   // the CC0 demo head (FLAME data never ships), in mm
const P = Array.from(skinGeo.getAttribute('position').array), n = P.length / 3;
const d = { faces: Array.from(skinGeo.index.array) };

const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[3 * i + a]); hi[a] = Math.max(hi[a], P[3 * i + a]); }
const C = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 + 12, (lo[2] + hi[2]) / 2 - 6);
// The region weights and the nose-out order: forming.ts formingWeights, the draft's masks read from the CC0 head's shape.
const { region: rg, order } = formingWeights(P, d.faces);
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3));
geo.setAttribute('aRegion', new THREE.BufferAttribute(rg, 1));
geo.setAttribute('aOrder', new THREE.BufferAttribute(order, 1));
geo.setIndex(d.faces); geo.computeVertexNormals();

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(22, 1, 50, 5000);
const pivot = new THREE.Group(); pivot.position.copy(C); scene.add(pivot);
const U = { uTime: { value: 0 }, uProg: { value: 0 }, uLive: { value: 1 }, uScan: { value: 0 }, uC: { value: C }, uLo: { value: lo[1] }, uHi: { value: hi[1] } };

const skin = new THREE.Mesh(geo, new THREE.ShaderMaterial({
  uniforms: U, transparent: true, side: THREE.FrontSide,
  vertexShader: `attribute float aRegion, aOrder; varying float vR, vO, vRim; varying vec3 vObj, vN;
    void main() { vec4 mv = modelViewMatrix * vec4(position, 1.); vec3 nn = normalize(normalMatrix * normal);
      vRim = 1. - abs(dot(nn, normalize(-mv.xyz))); vR = aRegion; vO = aOrder; vObj = position; vN = nn; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform float uTime, uProg, uLive, uScan, uLo, uHi; uniform vec3 uC; varying float vR, vO, vRim; varying vec3 vObj, vN;
    float grid(float v) { float w = fwidth(v); return 1. - smoothstep(.0, w * 1.15, abs(fract(v - .5) - .5)); }
    void main() {
      vec3 p = vObj - uC;
      float lat = grid(p.y / 5.5);                                   // contour lines, 5.5 mm apart
      float lon = grid(atan(p.x, p.z) / (6.2831853 / 64.));          // 64 lines around the head
      float line = max(lat, lon * smoothstep(.98, .82, abs(p.y) / 120.));   // around-lines fade near the crown
      float wave = .55 + .45 * sin(dot(p, vec3(.026, .05, .018)) - uTime * 1.1);
      float y = (vObj.y - uLo) / (uHi - uLo), scan = exp(-pow((y - uScan) / .028, 2.)) * uLive;
      float locked = smoothstep(vO - .03, vO + .03, uProg * 1.1);
      float strength = vR * mix(.35 + .65 * wave * uLive + .3 * (1. - uLive), 1., locked * .6) + scan * .8 * vR;
      vec3 lav = vec3(.46, .53, .66), ink = vec3(.11, .11, .12);
      vec3 lineCol = mix(lav, ink, locked);
      float key = clamp(dot(vN, normalize(vec3(-.75, .45, .45))) * .6 + .45, 0., 1.);
      vec3 base = mix(vec3(.62, .63, .67), vec3(.96, .96, .95), key);              // soft clay with a form light
      base = mix(base, vec3(.72, .77, .86), pow(vRim, 2.) * .7);                      // cool at the rim
      float neck = smoothstep(uLo + 16., uLo + 72., vObj.y);                          // the neck fades out
      float aBase = ((.5 + .3 * (1. - key)) * (.55 + .45 * vR) + .3 * pow(vRim, 3.)) * neck;
      float aLine = line * clamp(strength, 0., 1.) * .9 * neck;
      vec3 col = mix(base, lineCol, aLine / max(aLine + aBase * (1. - aLine), 1e-3));
      gl_FragColor = vec4(col, clamp(aBase + aLine, 0., 1.));
    }`,
}));
skin.position.copy(C).negate(); pivot.add(skin);

// Strands and particles round the head (MC, 5 Dec: like a voice-assistant orb, lines blown as if by wind). Each
// bundle is a few thin lines close together that flutter: their radius and height ripple with angle and time, a
// little differently per line. A bright arc runs along each. Fine particles are carried along the same swirl.
// Everything is computed in the shaders from one time uniform; the CPU only turns the bundles.
const R = Math.max(hi[0] - lo[0], hi[2] - lo[2]) / 2;
const LAV = 'vec3(.30, .36, .52)', INK = 'vec3(.11, .11, .12)';
function bundle(r, tilt, spin, run, alpha, phase, count = 5) {
  const N = 200, pos = [], u = [], k = [];
  for (let s = 0; s < count; s++) for (let i = 0; i < N; i++) for (const e of [i, i + 1]) {
    pos.push(0, 0, 0); u.push(e / N); k.push(count > 1 ? s / (count - 1) * 2 - 1 : 0); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('aU', new THREE.Float32BufferAttribute(u, 1)); g.setAttribute('aK', new THREE.Float32BufferAttribute(k, 1));
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
    uniforms: { uT: U.uTime, uL: U.uLive, uA: { value: alpha }, uS: { value: run }, uP: { value: phase }, uR: { value: r } },
    vertexShader: `attribute float aU, aK; uniform float uT, uL, uP, uR; varying float vU, vF, vK;
      void main() { float a = aU * 6.2831853, w = uT, amp = .35 + .65 * uL;
        // A slow, low swell, not a shake (MC, 5 Dec: "çizgiler çok böyle sallanmasın").
        float rr = uR * (1. + amp * (.022 * sin(3. * a + w * .8 + uP * 6.) + .012 * sin(2. * a - w * .6 + aK * 1.3))) + aK * 2.2;
        float yy = amp * uR * .035 * sin(2. * a - w * .7 + uP * 4. + aK * .5);
        vec4 mv = modelViewMatrix * vec4(cos(a) * rr, yy, sin(a) * rr, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
        vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vU = aU; vK = aK; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform float uT, uA, uS, uP; varying float vU, vF, vK;
      void main() { float h = fract(vU - uT * uS + uP + vK * .025), arc = smoothstep(.0, .28, h) * (1. - smoothstep(.28, .32, h));
        gl_FragColor = vec4(mix(${LAV}, ${INK}, arc * .75), min(1., uA * (.35 + .65 * vF) * (.55 + .45 * arc) * (1. - .35 * abs(vK)))); }` });
  const grp = new THREE.Group(); grp.rotation.set(tilt[0], 0, tilt[1]); grp.add(new THREE.LineSegments(g, m)); grp.userData.spin = spin; return grp;
}
// radius, tilt, turn speed (rad/s), arc speed, alpha, phase
const rings = [
  bundle(R * 1.16, [.16, .08], .62, .22, 1, 0), bundle(R * 1.32, [-.3, -.2], -.48, .17, .9, .5), bundle(R * 1.08, [1.22, .32], .74, .28, .75, .2),
  bundle(R * 1.46, [.42, -.36], .4, .15, .72, .7), bundle(R * 1.24, [-.9, .5], -.66, .25, .7, .35), bundle(R * 1.56, [.06, .62], .34, .12, .58, .9, 4),
  bundle(R * 1.38, [1.5, -.2], -.56, .2, .55, .15, 4),
];
rings[0].position.y = 10; rings[1].position.y = -6; rings[3].position.y = 4;
// Particles: dots on a loose shell, swept round the head with the strands; each one drifts up and down and twinkles.
const PN = 520, pa = [], pr = [], py = [], ps = [], pz = [], ph = [];
for (let i = 0; i < PN; i++) { pa.push(Math.random() * 6.283); pr.push(1.05 + Math.random() * .6); py.push((Math.random() * 2 - 1) * R * .95);
  ps.push(.35 + Math.random() * .9); pz.push(1.8 + Math.random() * 3); ph.push(Math.random()); }
const pg = new THREE.BufferGeometry();
pg.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * PN), 3));
for (const [name, arr] of [['aA', pa], ['aR', pr], ['aY', py], ['aS', ps], ['aZ', pz], ['aP', ph]]) pg.setAttribute(name, new THREE.Float32BufferAttribute(arr, 1));
const motes = new THREE.Points(pg, new THREE.ShaderMaterial({ transparent: true, depthWrite: false,
  uniforms: { uT: U.uTime, uL: U.uLive, uA: { value: 1 }, uR: { value: R }, uPx: { value: Math.min(devicePixelRatio, 2) } },
  vertexShader: `attribute float aA, aR, aY, aS, aZ, aP; uniform float uT, uL, uR, uPx; varying float vF, vTw;
    void main() { float a = aA + uT * aS * .8, r = uR * aR * (1. + .02 * sin(a * 3. + uT * .9 + aP * 6.3));
      float y = aY + 3.5 * sin(uT * .8 + aP * 6.3) * (.4 + .6 * uL);
      vec4 mv = modelViewMatrix * vec4(cos(a) * r, y, sin(a) * r, 1.), c = modelViewMatrix * vec4(0., 0., 0., 1.);
      vF = clamp((mv.z - c.z) / uR * .5 + .5, 0., 1.); vTw = .45 + .55 * sin(uT * 3.3 + aP * 40.);
      gl_PointSize = aZ * uPx * (.7 + .5 * vF); gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform float uA; varying float vF, vTw;
    void main() { float d = length(gl_PointCoord - .5); if (d > .5) discard;
      gl_FragColor = vec4(mix(${LAV}, ${INK}, .35 * vF), uA * (1. - smoothstep(.3, .5, d)) * (.4 + .6 * vF) * vTw); }` }));
motes.rotation.set(.12, 0, .06);
pivot.add(...rings, motes);

function size() {
  const w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h;
  const fit = Math.max((hi[1] - lo[1]) * 1.16, R * 3.1 / camera.aspect);
  camera.position.set(C.x, C.y + 24, C.z + fit / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))));
  camera.lookAt(C.x, C.y - 6, C.z); camera.updateProjectionMatrix();
}
new ResizeObserver(size).observe(stage); size();

let last = 0, t = 0, live = 1, settle = 0;
function frame(now) {
  if (!stop.on) return;
  requestAnimationFrame(frame);
  if (document.hidden || now - last < 1000 / 30) return;
  const dt = Math.min(.1, (now - last) / 1000); last = now;
  const j = window.__job || { status: 'queued', progress: 0 };
  const running = j.status === 'running' || j.status === 'queued';
  live += ((running ? 1 : 0) - live) * Math.min(1, dt * 2.2);
  settle += ((j.status === 'done' ? 1 : 0) - settle) * Math.min(1, dt * 1.6);
  t += dt * (still ? 0 : (.25 + .75 * live) * 1.7);   // about 1.7× the old pace (MC, 5 Dec: faster)
  U.uTime.value = t; U.uLive.value = still ? 0 : live;
  U.uProg.value += ((j.status === 'done' ? 1.2 : j.progress) - U.uProg.value) * Math.min(1, dt * 2.5);
  U.uScan.value = 1.15 - ((t * .2) % 1.3);
  pivot.scale.setScalar(1 + .02 * Math.sin(t * 1.1) * live);
  pivot.rotation.set(-.03 + Math.sin(t * .29) * .05 * live, -.42 + Math.sin(t * .37) * .38 * live + .1 * settle, 0);
  const dim = (1 - .7 * settle) * (j.status === 'failed' ? .35 : 1);
  rings.forEach(r => { if (!still) r.rotation.y += dt * r.userData.spin * (.3 + .7 * live); r.children[0].material.uniforms.uA.value = (r.userData.a ??= r.children[0].material.uniforms.uA.value) * dim; });
  motes.material.uniforms.uA.value = dim;
  renderer.render(scene, camera);
  stage.classList.add('ready');
}
requestAnimationFrame(frame);
stop.free.push(() => { renderer.dispose(); renderer.forceContextLoss(); });
}
