// Mock preview page for the ML output folder. A dev tool, not the product. Nothing leaves the browser.
// Units: JSON files are mm, head.glb and the Three.js scene are meters (mm / 1000).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { applyTools, computeNormals, weldGroups } from './apply_tools.mjs';

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls, parent) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  parent?.append(e);
  return e;
};
const status = (msg) => ($('status').textContent = msg);

// One canvas, two viewports (before | after), one camera, so both always show the same view.
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setScissorTest(true);
const camera = new THREE.PerspectiveCamera(20, 1, 0.05, 5);
const controls = new OrbitControls(camera, canvas); // assumes up = +Y, true for all 6 standard views
controls.minDistance = 0.1;
controls.maxDistance = 3;
const scenes = [new THREE.Scene(), new THREE.Scene()];
const lights = scenes.map((s) => {
  s.background = new THREE.Color(0x2a2f38);
  s.add(new THREE.HemisphereLight(0xffffff, 0x555566, 1.5));
  const l = new THREE.DirectionalLight(0xffffff, 2.5); // follows the camera
  s.add(l);
  return l;
});
let dirty = true; // draw only when something changed, to keep the GPU quiet
let size = [0, 0];
controls.addEventListener('change', () => (dirty = true));

(function render() {
  requestAnimationFrame(render);
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  if (w !== size[0] || h !== size[1]) {
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w, h, false);
    size = [w, h];
    dirty = true;
  }
  if (!dirty || w < 4 || h < 1) return;
  dirty = false;
  const half = Math.floor(w / 2);
  camera.aspect = (half - 1) / h;
  camera.updateProjectionMatrix();
  scenes.forEach((scene, k) => {
    const x = k * (half + 1);
    renderer.setViewport(x, 0, half - 1, h);
    renderer.setScissor(x, 0, half - 1, h);
    lights[k].position.copy(camera.position);
    renderer.render(scene, camera);
  });
})();

// ---------------------------------------------------------------- loading
let model = null; // everything about the open folder

$('folder').addEventListener('change', async (e) => {
  try {
    status('Loading...');
    await openFolder([...e.target.files]);
  } catch (err) {
    status(`Could not open the folder: ${err.message ?? err}`);
    console.error(err);
  }
});

const plain = (a) => Float32Array.from({ length: a.count * a.itemSize }, (_, k) => a.getComponent(Math.floor(k / a.itemSize), k % a.itemSize));

async function openFolder(files) {
  const pick = (name) => files.filter((f) => f.name === name).sort((a, b) => a.webkitRelativePath.length - b.webkitRelativePath.length)[0];
  const json = async (name) => {
    const f = pick(name);
    if (!f) return null;
    try { return JSON.parse(await f.text()); } catch (err) { throw new Error(`${name}: ${err.message}`); }
  };
  const glb = pick('head.glb');
  const tools = await json('tools.json');
  if (!glb || !tools) throw new Error('head.glb and tools.json are required.');
  const [landmarks, views, report] = await Promise.all(['landmarks.json', 'views.json', 'report.json'].map(json));

  let src;
  (await new GLTFLoader().parseAsync(await glb.arrayBuffer(), '')).scene.traverse((o) => { if (o.isMesh && !src) src = o; });
  if (!src?.geometry.index) throw new Error('head.glb needs one indexed mesh.');
  const g = src.geometry;
  const n = g.attributes.position.count;
  const base = Float64Array.from(plain(g.attributes.position), (v) => v * 1000); // meters to mm
  const index = Uint32Array.from(g.index.array);
  const weld = weldGroups(base);
  const notes = [];
  if (tools.mesh.vertex_count !== n) notes.push(`tools.json says ${tools.mesh.vertex_count} vertices, head.glb has ${n}.`);
  for (const t of tools.tools) if (Math.max(...t.indices) >= n) throw new Error(`tool ${t.id} points past the last vertex.`);

  const normals = g.attributes.normal ? plain(g.attributes.normal) : computeNormals(base, index, weld);
  const uv = g.attributes.uv ? plain(g.attributes.uv) : new Float32Array(2 * n);
  const geometry = (pos) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(pos, (v) => v / 1000), 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(Float32Array.from(normals), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n).fill(1), 3));
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    return geo;
  };
  const material = src.material;
  const geos = [geometry(base), geometry(base)]; // before, after
  const meshes = geos.map((geo) => new THREE.Mesh(geo, material));
  const names = Object.keys(landmarks?.points ?? {});
  const dots = scenes.map(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * names.length), 3));
    const p = new THREE.Points(geo, new THREE.PointsMaterial({ color: 0xffdd33, size: 7, sizeAttenuation: false, depthTest: false }));
    p.visible = $('lm').checked;
    p.frustumCulled = false;
    return p;
  });

  if (model) {
    scenes.forEach((s, k) => s.remove(model.meshes[k], model.dots[k]));
    model.geos.forEach((geo) => geo.dispose());
    model.material.dispose();
  }
  scenes.forEach((s, k) => s.add(meshes[k], dots[k]));
  model = { n, base, index, weld, tools: tools.tools, geos, meshes, dots, material, map: material.map, landmarks, names, sliders: {} };

  $('measures').replaceChildren();
  buildTools();
  buildViews(views ?? { fov_deg: 20, views: [{ id: 'front', label: { tr: 'Ön' }, position: [0, 20, 980], target: [0, 20, 80], up: [0, 1, 0] }] });
  showReport(report);
  $('weights').replaceChildren(Object.assign(el('option', '(none, show texture)'), { value: '' }), ...tools.tools.map((t) => Object.assign(el('option', t.label.tr), { value: t.id })));
  $('weights').value = '';
  if (!landmarks) notes.push('landmarks.json missing: no landmark dots or measurements.');
  if (!views) notes.push('views.json missing: only a default front camera.');
  status(`Loaded ${n} vertices, ${tools.tools.length} tools.\n${notes.join('\n')}`.trim());
  update();
}

// ---------------------------------------------------------------- tools
const values = () => Object.fromEntries(model.tools.map((t) => [t.id, +model.sliders[t.id].value]));

function update() {
  const out = applyTools(model.base, model.tools, values()); // mm, from the base positions
  const pos = model.geos[1].attributes.position;
  for (let i = 0; i < out.length; i++) pos.array[i] = out[i] / 1000;
  pos.needsUpdate = true;
  const nrm = model.geos[1].attributes.normal;
  nrm.array.set(computeNormals(out, model.index, model.weld));
  nrm.needsUpdate = true;
  model.geos[1].computeBoundingSphere();
  const P = (positions, name) => { const i = model.landmarks.points[name].index; return [0, 1, 2].map((c) => positions[3 * i + c]); };
  model.dots.forEach((dot, k) => {
    const from = k ? out : model.base;
    model.names.forEach((name, j) => dot.geometry.attributes.position.array.set(P(from, name).map((v) => v / 1000), 3 * j));
    dot.geometry.attributes.position.needsUpdate = true;
  });
  if (model.landmarks) showMeasures(P, out);
  dirty = true;
}

function buildTools() {
  const box = $('tools');
  box.replaceChildren();
  for (const t of model.tools) {
    const row = el('div', undefined, 'tool', box);
    const label = el('label', undefined, undefined, row);
    label.title = `${t.id} (${t.level}), view ${t.reference_view}, ${t.indices.length} vertices, ${t.kind}`;
    el('span', t.label.tr + (t.level === 'extra' ? ' *' : ''), undefined, label);
    const readout = el('output', undefined, undefined, label);
    const slider = el('input', undefined, undefined, row);
    Object.assign(slider, { type: 'range', min: t.min, max: t.max, step: t.step });
    slider.value = t.default;
    const decimals = (String(t.step).split('.')[1] ?? '').length;
    slider.show = () => (readout.textContent = `${(+slider.value).toFixed(decimals)} ${t.unit}`);
    slider.addEventListener('input', () => { slider.show(); update(); });
    slider.show();
    model.sliders[t.id] = slider;
  }
}

$('reset').onclick = () => {
  if (!model) return;
  for (const t of model.tools) { model.sliders[t.id].value = t.default; model.sliders[t.id].show(); }
  update();
};

// Heat map of one tool's weights on both heads: gray = not in the tool, blue = 0, red = 1.
$('weights').onchange = (e) => {
  const tool = model?.tools.find((t) => t.id === e.target.value);
  const color = new Float32Array(3 * model.n).fill(0.3);
  tool?.indices.forEach((vi, j) => {
    const jet = (k) => Math.max(0, Math.min(1, 1.5 - Math.abs(4 * tool.weights[j] - k)));
    color.set([jet(3), jet(2), jet(1)], 3 * vi);
  });
  for (const geo of model.geos) { geo.attributes.color.array.set(color); geo.attributes.color.needsUpdate = true; }
  model.material.map = tool ? null : model.map;
  model.material.vertexColors = !!tool;
  model.material.needsUpdate = true;
  dirty = true;
};

$('lm').onchange = (e) => { model?.dots.forEach((d) => (d.visible = e.target.checked)); dirty = true; };

// ---------------------------------------------------------------- views
function buildViews(views) {
  const box = $('views');
  box.replaceChildren();
  const go = (v) => {
    camera.fov = views.fov_deg;
    camera.position.fromArray(v.position).divideScalar(1000);
    controls.target.fromArray(v.target).divideScalar(1000);
    camera.up.fromArray(v.up);
    camera.updateProjectionMatrix();
    controls.update();
    dirty = true;
  };
  for (const v of views.views) el('button', v.label.tr, undefined, box).onclick = () => go(v);
  go(views.views.find((v) => v.id === 'front') ?? views.views[0]);
}

// ---------------------------------------------------------------- panels
const sub = (a, b) => a.map((v, i) => v - b[i]);
const angleYZ = (a, o, b) => { // angle at o between a and b, in the YZ plane, degrees
  const [u, v] = [sub(a, o).slice(1), sub(b, o).slice(1)];
  return (Math.acos((u[0] * v[0] + u[1] * v[1]) / Math.hypot(...u) / Math.hypot(...v)) * 180) / Math.PI;
};
const MEASURES = [ // docs/ML_INTERFACE.md section 6
  ['Nasofrontal angle (deg)', (P) => angleYZ(P('glabella'), P('nasion'), P('pronasale'))],
  ['Nasolabial angle (deg)', (P) => angleYZ(P('columella'), P('subnasale'), P('labrale_superius'))],
  ['Tip projection (mm)', (P) => Math.abs(P('pronasale')[2] - (P('alar_crease_left')[2] + P('alar_crease_right')[2]) / 2)],
  ['Nose length (mm)', (P) => Math.hypot(...sub(P('nasion'), P('pronasale')))],
  ['Alar base width (mm)', (P) => Math.hypot(...sub(P('alar_crease_left'), P('alar_crease_right')))],
];

function showMeasures(P, out) {
  const table = el('table');
  el('tr', undefined, undefined, table).append(el('td', ''), el('td', 'before'), el('td', 'after'), el('td', 'change'));
  for (const [name, f] of MEASURES) {
    const [b, a] = [f((n) => P(model.base, n)), f((n) => P(out, n))];
    el('tr', undefined, undefined, table).append(el('td', name), ...[b, a, a - b].map((v) => el('td', v.toFixed(2))));
  }
  $('measures').replaceChildren(table);
}

function showReport(r) {
  const box = $('report');
  box.replaceChildren();
  if (!r) return el('div', 'report.json missing', 'warning', box);
  el('div', `${r.ok ? 'ok' : 'FAILED'}, total ${(r.total_ms / 1000).toFixed(1)} s`, undefined, box);
  const table = el('table', undefined, undefined, box);
  const longest = Math.max(...r.stages.map((s) => s.ms));
  for (const s of r.stages) {
    const row = el('tr', undefined, undefined, table);
    el('td', s.id, undefined, row);
    el('td', `${s.ms} ms`, undefined, row);
    el('div', undefined, 'bar', el('td', undefined, undefined, row)).style.width = `${(100 * s.ms) / longest}%`;
  }
  el('h2', 'Warnings', undefined, box);
  if (!r.warnings.length) el('div', 'none', undefined, box);
  for (const w of r.warnings) el('div', `${w.severity} ${w.code}${w.view ? ` (${w.view})` : ''}: ${w.message}`, w.severity, box);
  el('h2', 'Inputs and versions', undefined, box);
  el('div', `views used: ${r.inputs.views_used.join(', ')}`, undefined, box);
  for (const [k, v] of Object.entries(r.versions)) el('div', `${k}: ${v}`, undefined, box);
  if (r.metrics) el('div', `metrics: ${JSON.stringify(r.metrics)}`, undefined, box);
}
