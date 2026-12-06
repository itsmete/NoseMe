// The editor and compare screens: web/design/drafts/tool-panel.html and compare.html, MC's approved drafts, in the
// app. EDIT_BODY and COMPARE_BODY are the drafts' <body> markup as written there, and the template strings below
// (toolRow, renderViews, moveGhost, improveMenu, tabs, renderPanel, the steps, the icons) are the drafts' own,
// unchanged. The 3D is the app's: viewer.ts with the job's head, tools.json, landmarks.json and the edits kept per
// job; the logic of editor-state.ts, tool-row.ts, peek.ts, improve.ts, presets.ts, ideal-band.ts, compare.ts,
// region.ts, orig-line.ts and measure-lines.ts drives the drafts' markup. The app has editing and comparing in one
// screen with modes; the drafts are two pages, so each mode mounts its own draft and the viewer's canvas moves into
// that draft's #canvas. Left out, as draft-only: the idea trials switches, the notes widget, ?head / ?job, the noHead
// text, and the drafts' own head loading and deform.
// @ts-nocheck: the drafts' code as written.
/* eslint-disable */
import { api } from "../api";
import { keepInside, splitAt, splitKey, stacked } from "../compare";
import { signedMove } from "../diffmap";
import { analyse, MEASURES, pointsAt, RAW, summary } from "../measure";
import { measureLines } from "../measure-lines";
import { origLine } from "../orig-line";
import { canUndo, changes, commit, initial, isUndoKey, preview, reset, restored, setValue, undo } from "../editor-state";
import { endsHold, HINT_MS, hold, holdKeyOf, idle, isPeekKey, peekAt, peekDisabled, shownValues } from "../peek";
import { splitLevels, toolsCheck } from "../panel";
import { drawSheet, sheetChanges } from "../sheet";
import { toolRegion } from "../region";
import { hoverDelay, shownRow, stepFrom, STEP_BUTTON } from "../tool-row";
import { usablePresets, presetOn, presetTarget } from "../presets";
import { glideAt, glideEase, idealValues, measurer, menuKey, snapValues } from "../improve";
import { BAND_STEPS, bandScores, pickBand, TOTAL_ROWS } from "../ideal-band";
import { applyTools, computeNormals, weldGroups } from "../tools";
import { createViewer, loadHead } from "../viewer";
import { loadEditor } from "../editor-load";
import { openExport } from "../export-sheet";
import { t as T } from "../strings";
import { chrome, nav, openDelete } from "./chrome";
import { mountDraft } from "./page";
import J from "./strings.tr.json";

export const EDIT_BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <ol class="steps" id="steps"></ol>
  <button class="link del" id="delete"></button>
</header>
<div class="app">
  <section class="stage" aria-label="Model">
    <div class="canvas" id="canvas">
      <svg id="overlay" aria-hidden="true"></svg>
      <div class="state" id="state"></div>
    </div>
    <div class="peek-wrap">
      <button type="button" class="peek" id="peek" aria-pressed="false" aria-describedby="peek-tip" disabled></button>
      <label class="line-sw"><svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-dasharray="2.5 2.5" aria-hidden="true"><path d="M5 2.5c1.5 3 4.5 6.5 7 9.5-1 .8-2.5 1-4 1.5"/></svg><span>Orijinal çizgi</span><input type="checkbox" id="orig-line"><span class="sw" aria-hidden="true"></span></label>
      <span class="peek-tip" id="peek-tip" role="status"></span>
    </div>
    <div class="views" id="views" role="group" aria-label="Standart görünümler"></div>
  </section>

  <aside class="panel" aria-label="Burun araçları">
    <header class="panel-head">
      <div class="title-row"><h2 id="t-title"></h2>
        <div class="improve-wrap"><button type="button" class="improve" id="improve" aria-haspopup="menu" aria-expanded="false" aria-controls="improve-menu"></button>
          <div class="menu" role="menu" id="improve-menu" hidden></div></div></div>
      <div class="presets" id="presets" hidden></div>
    </header>
    <div class="tools" id="tools"></div>
    <footer class="panel-foot">
      <button class="btn btn-secondary" id="undo"></button>
      <button class="btn btn-secondary" id="reset-all"></button>
      <button class="btn btn-primary" id="compare"></button>
    </footer>
  </aside>
</div>`;

export const COMPARE_BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <ol class="steps" id="steps"></ol>
  <span aria-hidden="true"></span>   <!-- "Düzenlemeye dön" moved into the stage -->
</header>

<div class="app">
  <section class="stage" aria-label="Öncesi ve sonrası">
    <div class="canvas" id="canvas"><svg id="overlay" aria-hidden="true"></svg><div class="state" id="state"></div></div>
    <div class="label" id="l-before"></div>
    <div class="label" id="l-after"></div>
    <div class="curtain" id="curtain" hidden>
      <div class="knob" id="knob" role="slider" tabindex="0" aria-valuemin="0" aria-valuemax="100">
        <svg viewBox="0 0 26 26" fill="none" style="stroke: var(--panel)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 8l-5 5 5 5M16 8l5 5-5 5"/></svg>
      </div>
    </div>
    <div class="controls">
      <a class="back" id="back" href="tool-panel.html"></a>
      <div class="tabs" id="mode" role="group"></div>
      <div class="toggles">
        <label class="toggle"><input type="checkbox" id="t-measures" checked><span id="tl-measures"></span></label>
        <label class="toggle"><input type="checkbox" id="t-diff"><span id="tl-diff"></span></label>
        <label class="toggle"><input type="checkbox" id="t-balance"><span id="tl-balance"></span></label>
      </div>
    </div>
    <div class="legend" id="legend"></div>
    <div class="tabs views" id="views" role="group"></div>
  </section>

  <aside class="panel" aria-labelledby="a-title">
    <header class="panel-head">
      <h2 class="h2" id="a-title"></h2>
      <div class="summary"><span class="big" id="sum-after"></span><span class="small muted" id="sum-text"></span></div>
      <div class="tabs tabs-small" id="bands" role="group"></div>
    </header>
    <div class="list" id="list"></div>
    <p class="caveat" id="caveat"></p>
    <footer class="panel-foot">
      <button class="btn" id="open-sheet"></button>
      <button class="btn btn-primary" id="open-export"></button>
    </footer>
  </aside>
</div>

<div class="scrim" id="scrim" hidden>
  <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="x-title" id="sheet"></div>
</div>`;

export interface DraftEditorCtx {
  job: { id: string };
  /** "Verilerimi sil" once asked (the draft's sheet asks). */
  wipe(): void;
  /** "Baştan başla" once asked (nav.js's sheet asks). */
  restartAll(): void;
  /** Opens a passed step's screen (nav.js links). */
  go(href: string): void;
  /** The processing screen is still up (#396): leave it until the editor can draw, so nothing blinks in between. */
  keep?: boolean;
  /** Stops the processing screen; called when this page replaces it. */
  release?: () => void;
  /** Test hook: a stand-in viewer where the browser has no WebGL. */
  makeViewer?: typeof createViewer;
}

/** Parses a draft body into its top-level nodes and a finder over them (both drafts use the same ids). */
function part(html) {
  const tpl = document.createElement("template");
  tpl.innerHTML = html;
  const nodes = [...tpl.content.childNodes];
  const $ = (s) => { for (const n of nodes) if (n.nodeType === 1) { if (n.matches(s)) return n; const f = n.querySelector(s); if (f) return f; } return null; };
  for (const n of nodes) if (n.nodeType === 1) for (const a of [...(n.matches('a[href="home.html"]') ? [n] : []), ...n.querySelectorAll('a[href="home.html"]')]) a.href = "/";
  return { nodes, $ };
}

/** Shows the editor for a done job. Returns the cleanup. */
export function editorPage(ctx: DraftEditorCtx): () => void {
  const E = part(EDIT_BODY), C = part(COMPARE_BODY);
  const stop = { on: true, free: [] };
  let m = null, page = null, shown = false;
  function mount(which) {
    if (page === which && m) return;
    m?.done();
    m = mountDraft(which, which === "tool-panel" ? "arrows-on" : "");   // the clickable arrows MC kept from the idea trials (6 Dec)
    m.add(...(which === "tool-panel" ? E : C).nodes);
    page = which;
  }
  const showPage = () => { if (!shown) { shown = true; ctx.release?.(); mount("tool-panel"); } };
  staticEdit(E, ctx);
  staticCompare(C);
  E.$('#state').textContent = J.editor.loading;
  if (!ctx.keep) showPage();
  void loadEditor(ctx.job, { json: api.jsonFile, head: loadHead }).then((r) => {
    if (!stop.on) return;
    showPage();
    if (r.kind === "error") { E.$('#state').textContent = r.message; return; }
    try {
      const ed = bind(E, C, r, ctx.job.id, (which) => mount(which), ctx, ctx.makeViewer);
      stop.free.push(ed.dispose);
    } catch (e) {
      console.error(e);
      E.$('#state').textContent = T.noWebgl;
    }
  });
  return () => { stop.on = false; stop.free.forEach((f) => f()); m?.done(); document.body.classList.remove("peeking"); };
}

/* ---------- tool-panel.html init(): the static text, as in the draft ---------- */
// The four-point sparkle that AI tools use: a large star and a small one.
const SPARK = '<svg viewBox="0 0 18 18" fill="currentColor" aria-hidden="true"><path d="M7.5 2c.5 3.1 2 4.6 5.1 5.1-3.1.5-4.6 2-5.1 5.1-.5-3.1-2-4.6-5.1-5.1C5.5 6.6 7 5.1 7.5 2z"/><path d="M13.8 10.6c.25 1.5 1 2.25 2.5 2.5-1.5.25-2.25 1-2.5 2.5-.25-1.5-1-2.25-2.5-2.5 1.5-.25 2.25-1 2.5-2.5z"/></svg>';
const fill = (t, p) => t.replace(/\{(\w+)\}/g, (_, k) => p[k]);
function staticEdit({ $ }, ctx) {
  const S = { ...J.editor, views: J.views, tools: J.tools };
  $('#steps').innerHTML = Object.entries(J.app.steps).map(([k, v], i) =>
    `<li class="${['photos', 'model'].includes(k) ? 'done' : ''}" ${k === 'edit' ? 'aria-current="step"' : ''}><span class="num">${i + 1}</span><span class="step-name">${v}</span></li>`).join('');
  $('#delete').textContent = J.app.deleteData;
  $('#delete').onclick = () => openDelete($('#delete'), ctx.wipe);   // in place, as in the app (sheets.js)
  $('#t-title').textContent = S.title;
  $('#improve').innerHTML = SPARK + S.improve;
  $('#undo').textContent = S.undo;
  $('#reset-all').textContent = S.resetAll;
  $('#peek').innerHTML = `<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 9s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5S1.5 9 1.5 9z"/><circle cx="9" cy="9" r="2.3"/></svg>${S.peek}<kbd aria-hidden="true">O</kbd>`;
  $('#peek-tip').textContent = S.peekHint;
  $('#compare').innerHTML = `<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="3" width="14" height="12" rx="2.5"/><path d="M9 1.5v15"/><path d="M5 7.5L3.8 9 5 10.5M13 7.5l1.2 1.5-1.2 1.5"/></svg>${S.compare}`;
  const bar = $('.topbar');
  nav(bar, { photos: "/fotograflar" }, ctx.go, ctx.restartAll);
  chrome(bar);
}

/* ---------- compare.html: the static text, as in the draft ---------- */
// Pafta: a page with the six views; export: down into a tray (MC, 6 Dec).
const IC_SHEET = '<svg class="ic" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><rect x="2.5" y="3" width="13" height="12" rx="2"/><path d="M6.8 3v12M11.2 3v12M2.5 9h13"/></svg>';
const IC_EXPORT = '<svg class="ic" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 2.5v8.5M5.5 7.5L9 11l3.5-3.5"/><path d="M2.5 11.5v2a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2v-2"/></svg>';
const I_SIDE = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><rect x="1.8" y="3.5" width="6.2" height="11" rx="1.6"/><rect x="10" y="3.5" width="6.2" height="11" rx="1.6"/></svg>';
const I_CURTAIN = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="1.8" y="3.5" width="14.4" height="11" rx="2"/><path d="M9 1.5v15M6.2 7.6L4.8 9l1.4 1.4M11.8 7.6L13.2 9l-1.4 1.4"/></svg>';
function staticCompare({ $ }) {
  const S = J;
  $('#steps').innerHTML = Object.entries(S.app.steps).map(([k, v], i) =>
    `<li class="${k !== 'compare' ? 'done' : ''}" ${k === 'compare' ? 'aria-current="step"' : ''}><span class="num">${i + 1}</span><span class="step-name">${v}</span></li>`).join('');
  $('#back').innerHTML = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 9H3.5M7.5 5L3.5 9l4 4"/></svg>' + S.compare.backToEdit;
  $('#l-before').textContent = S.compare.before;   // no ring or disc on the chips (MC, 6 Dec)
  $('#l-after').textContent = S.compare.after;
  $('#tl-measures').textContent = S.compare.measures;
  $('#tl-diff').textContent = S.compare.diffMap;
  $('#tl-balance').textContent = S.compare.balance;
  $('#a-title').textContent = S.analysis.title;
  $('#caveat').textContent = S.analysis.caveatShort;
  $('#open-sheet').innerHTML = IC_SHEET + S.compare.sheet;
  $('#open-export').innerHTML = IC_EXPORT + S.compare.export;
}

/** compare.html tabs(): a tab bar with the gliding ghost. */
function tabs(el, items, current, onPick) {
  el.innerHTML = '<span class="ghost" aria-hidden="true"></span>' + items.map(([id, label]) => `<button type="button" data-id="${id}" aria-pressed="${id === current}">${label}</button>`).join('');
  const g = el.querySelector('.ghost');
  el.onpointerover = e => { const b = e.target.closest('button'); if (!b) return; g.style.width = b.offsetWidth + 'px'; g.style.transform = `translateX(${b.offsetLeft}px)`; g.classList.add('on'); };
  el.onpointerleave = () => g.classList.remove('on');
  el.onclick = e => { const b = e.target.closest('button'); if (!b) return; el.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); onPick(b.dataset.id); };
}

/* ---------- the app's editor logic (editor.ts) on the drafts' elements ---------- */
function bind(E, C, r, jobId, mount, ctx, make = createViewer) {
  const { head, tools: toolsFile, views, landmarks } = r;
  const S = { ...J.editor, views: Object.fromEntries(views.views.map((v) => [v.id, v.label.tr])), tools: J.tools };
  const viewer = make(head, views.fov_deg);
  // The draft's #canvas holds the canvas and the overlays; the viewer's own box fills it.
  viewer.el.style.cssText = "position:absolute;inset:0";
  E.$('#state')?.remove(); C.$('#state')?.remove();
  const region = toolRegion(viewer, head.mesh);
  viewer.el.querySelector("svg.region path:not([class])")?.setAttribute("class", "boundary"); // the draft's class for the outline
  let editing = true;
  let current = null; // the standard view on screen, null once the user turns the head
  const fmt = (t, v) => {
    if (t.unit === 'percent') return `%${Math.round(v)}`;
    const n = Math.abs(v).toLocaleString('tr-TR', { maximumFractionDigits: 1 });
    const sign = v > 0 ? '+' : v < 0 ? '−' : '';
    return t.unit === 'deg' ? `${sign}${n}°` : `${sign}${n} mm`;
  };
  const stepLabel = (t, s) => t.unit === 'percent' ? `${s < 0 ? '−' : '+'}%${STEP_BUTTON.percent}` : fmt(t, s * STEP_BUTTON[t.unit]);

  function show(id, fly = true) {
    const view = views.views.find((v) => v.id === id);
    if (view) fly ? viewer.flyTo(view) : viewer.setView(view);
    current = view ? view.id : null;
    renderViews();
  }
  viewer.controls.addEventListener("start", () => { hoverBack = null; show(null); });
  const check = toolsCheck(head.base.length / 3, toolsFile);
  const tools = check === "ok" ? toolsFile.tools : [];
  viewer.limitNormals(tools.flatMap((x) => x.indices));
  const editsKey = jobId && `noseme.edits.${jobId}`;
  function loadEdits() { try { const raw = editsKey && sessionStorage.getItem(editsKey); return raw ? JSON.parse(raw) : null; } catch { return null; } }
  function saveEdits(values) { try { if (editsKey) sessionStorage.setItem(editsKey, JSON.stringify(values)); } catch { /* not kept */ } }
  const saved = loadEdits();
  const measureOf = landmarks ? measurer(head.base, tools, landmarks) : null;
  let rowBand = "general";
  let state = saved ? restored(tools, saved) : initial(tools);
  let pressFrom = null;
  region.onPress({
    start: () => { byHand(); viewer.controls.enabled = false; pressFrom = state; },
    step: (end) => {
      const tool = tools.find((x) => x.id === shownRow(hoverId, openId));
      if (tool) set(preview(state, tool, stepFrom(tool, state.values[tool.id] ?? 0, end === "pos" ? 1 : -1)));
    },
    end: () => { viewer.controls.enabled = true; if (pressFrom && state !== pressFrom) set(commit(state)); pressFrom = null; },
  });
  const out = applyTools(head.base, tools, state.values, new Float64Array(head.base.length));
  let frame = 0;
  const apply = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; applyTools(head.base, tools, state.values, out); draw(); if (diff) paintDiff(); measure(true); });
  };

  /* hold to see the original (peek.ts) on the draft's #peek */
  const peekBtn = E.$('#peek'), peekTip = E.$('#peek-tip');
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const peekOut = new Float64Array(head.base.length);
  let held = idle, peek = 0, peekFrom = 0, peekTo = 0, peekT0 = 0, peekFrame = 0, tipTimer = 0;
  function draw() { viewer.setPositions(peek ? applyTools(head.base, tools, shownValues(state.values, peek), peekOut) : out); }
  function stepPeek() { peek = peekAt(peekFrom, peekTo, performance.now() - peekT0, reduced.matches); draw(); peekFrame = peek === peekTo ? 0 : requestAnimationFrame(stepPeek); }
  function peekEvent(ev, key = null) {
    const next = hold(held, ev, performance.now(), peekBtn.disabled, key);
    if (next.hint) { clearTimeout(tipTimer); peekTip.classList.add("on"); tipTimer = window.setTimeout(() => peekTip.classList.remove("on"), HINT_MS); }
    const changed = next.hold.down !== held.down;
    held = next.hold;
    if (!changed) return;
    peekFrom = peek; peekTo = held.down ? 1 : 0; peekT0 = performance.now();
    peekBtn.setAttribute("aria-pressed", String(held.down));
    document.body.classList.toggle("peeking", held.down);
    sync();
    cancelAnimationFrame(peekFrame);
    stepPeek();
  }
  peekBtn.addEventListener("pointerdown", (e) => { if (e.button) return; try { peekBtn.setPointerCapture(e.pointerId); } catch { /* gone */ } peekEvent("press"); });
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) peekBtn.addEventListener(ev, () => peekEvent(ev));
  peekBtn.addEventListener("contextmenu", (e) => e.preventDefault());
  const activates = (e) => e.key === " " || e.key === "Enter";
  peekBtn.addEventListener("keydown", (e) => { if (activates(e)) { e.preventDefault(); if (!e.repeat) peekEvent("press", holdKeyOf(e.key)); } });
  peekBtn.addEventListener("keyup", (e) => { if (activates(e)) e.preventDefault(); });
  peekBtn.addEventListener("blur", () => peekEvent("blur"));
  // "Orijinal çizgi": the draft's switch drives orig-line.ts.
  const orig = landmarks ? origLine(viewer, head.mesh, head.base, landmarks, () => changes(state, tools).length > 0) : null;
  const lineIn = E.$('#orig-line');
  if (orig) { lineIn.checked = orig.on; lineIn.addEventListener("change", () => orig.set(lineIn.checked)); }
  else E.$('.line-sw').hidden = true;

  /* diff map (F16): the compare draft's #t-diff and #legend */
  let diff = null;
  function paintDiff() { viewer.setDiff(signedMove(head.base, out, diff.normals, diff.moves)); }
  const DIFF_IN = ['#C8D0DE', '#A9B5CC', '#7686A8', '#56658A', '#36405A'];
  const DIFF_OUT = ['#F3DCCF', '#ECB89F', '#E58A68', '#E8472C', '#A32913'];
  function setDiff(on) {
    if (!on) { diff = null; viewer.setDiff(null); }
    else {
      const n = head.base.length / 3;
      const index = head.mesh.geometry.index?.array ?? Uint32Array.from({ length: n }, (_, i) => i);
      diff = { normals: computeNormals(head.base, index, weldGroups(head.base)), moves: new Float32Array(n) };
      applyTools(head.base, tools, state.values, out);
      paintDiff();
    }
    const S = J, $ = C.$;
    const L = $('#legend'); L.classList.toggle('on', on); $('.app').classList.toggle('diff-on', on);
    // Inward reads right to left (2+ at the far end), outward left to right: the scale meets at 0,1 in the middle.
    const arrow = d => `<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
    const side = (cls, name, icon, cols, ticks) => `<div class="side ${cls}"><span class="side-name">${cls === 'in' ? icon + name : name + icon}</span>
    <div class="steps-row">${cols.map((c, i) => `<span class="sw" style="background:${c};--i:${cls === 'in' ? cols.length - 1 - i : i}"></span>`).join('')}</div>
    <div class="ticks">${ticks.map(t => `<span>${t}</span>`).join('')}</div></div>`;
    if (on) L.innerHTML = `<span class="tiny mid">${S.compare.diffLegend}</span><div class="scale">
    ${side('in', S.compare.diffIn, arrow('M8 2.5L4.5 6 8 9.5'), [...DIFF_IN].reverse(), ['2+', '1', '0,1'])}
    ${side('out', S.compare.diffOut, arrow('M4 2.5L7.5 6 4 9.5'), DIFF_OUT, ['0,1', '1', '2+'])}</div>`;
  }

  /* the tool rows: tool-panel.html toolRow(), bound to tool-row.ts's logic */
  const rows = new Map();
  let openId = null, hoverId = null, hoverEnd = null, intent = 0;
  const hover = (id) => { clearTimeout(intent); intent = window.setTimeout(() => { if (hoverId !== id) { hoverId = id; sync(); } }, hoverDelay(id)); };
  function toolRow(t) {
    const pct = (0 - t.min) / (t.max - t.min) * 100;
    return `<div class="tool" data-id="${t.id}">
    <button type="button" class="tool-head" aria-expanded="false">
      <span class="tool-name">${t.tr}</span><span class="tool-value"></span>
    </button>
    <div class="tool-body"><div class="in">
      <div class="slider">
        <div class="track"><div class="fill"></div><div class="zero" style="left:${pct}%"></div></div>
        <input type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="0" aria-label="${t.tr}">
      </div>
      <div class="steps">
        <button type="button" class="step" data-end="neg" aria-label="${S.tools[t.id].min}, ${stepLabel(t, -1)}">${stepLabel(t, -1)}</button>
        <button type="button" class="reset-one" hidden>${S.resetOne}</button>
        <button type="button" class="step" data-end="pos" aria-label="${S.tools[t.id].max}, ${stepLabel(t, 1)}">${stepLabel(t, 1)}</button>
      </div>
    </div></div>
  </div>`;
  }
  // The app's tools carry their own names (tools.json) and ends (strings.ts); the draft's row reads them as t.tr and S.tools.
  for (const tool of tools) S.tools = { ...S.tools, [tool.id]: S.tools[tool.id] ?? T.toolEnds[tool.id] ?? { min: "−", max: "+" } };
  const draftTool = (tool) => ({ id: tool.id, tr: tool.label.tr, min: tool.min, max: tool.max, step: tool.step, unit: tool.unit });
  function renderTools() {
    const { core, extra } = splitLevels(tools);
    E.$('#tools').innerHTML =
      `<p class="kicker">${S.core}</p>` + core.map(draftTool).map(toolRow).join('') +
      (extra.length ? `<p class="kicker">${S.extra}</p>` + extra.map(draftTool).map(toolRow).join('') : '');
    for (const tool of tools) rows.set(tool.id, rowOf(tool, E.$(`.tool[data-id="${tool.id}"]`)));
  }
  function rowOf(tool, el) {
    const pct = (x) => (x - tool.min) / (tool.max - tool.min) * 100;
    const input = el.querySelector('input'), neg = el.querySelector('[data-end="neg"]'), pos = el.querySelector('[data-end="pos"]');
    let real = null;
    return {
      el, input,
      band(b, of, total) {
        if (!b && !real) return;
        if (!real) { real = document.createElement('div'); real.className = 'real'; el.querySelector('.track').prepend(real); }
        real.hidden = !b;
        if (!b) return;
        real.classList.toggle('on', b.on);
        real.style.left = `calc(${b.from / of * 100}% - 4px)`; real.style.width = `calc(${(b.to - b.from) / of * 100}% + 8px)`;
        real.title = T.idealBand(b.best, total);
      },
      sync(v, shown) {
        el.classList.toggle('shown', shown);
        el.classList.toggle('changed', v !== tool.default);
        el.querySelector('.tool-head').setAttribute('aria-expanded', tool.id === openId);
        el.querySelector('.tool-value').textContent = fmt(tool, v);
        if (+input.value !== v) input.value = v;
        const fillEl = el.querySelector('.fill'), a = pct(Math.min(0, v)), b = pct(Math.max(0, v));
        fillEl.style.left = a + '%'; fillEl.style.width = (b - a) + '%';
        neg.disabled = v <= tool.min;
        pos.disabled = v >= tool.max;
        el.querySelector('.reset-one').hidden = v === tool.default;
      },
    };
  }

  /* İyileştir: the draft's menu template, improve.ts's search and glide */
  const improveBtn = E.$('#improve'), menu = E.$('#improve-menu');
  let glide = 0, gliding = false, presetGliding = false, pending = null; // pending: the running glide's { to, after }
  // A change by hand stops a glide where it is (#345 review); what is kept is the last committed step, until the hand's
  // own change commits (QA on master 576231e: a reload must not bring back a glide's target that never landed).
  const byHand = () => {
    glide++; presetGliding = false;
    if (gliding) { gliding = false; pending = null; state = { ...state, values: snapValues(tools, state.values) }; saveEdits(state.committed); }
  };
  // A new glide (İyileştir) over a running one (a preset) lands that one first, as its own undo step, so neither step
  // is lost and the preset chips read the landed values (QA on master 576231e).
  function finishGlide() {
    if (!gliding) return;
    const p = pending;
    glide++; gliding = false; pending = null;
    set(commit({ ...state, values: p.to }));
    p.after?.();
  }
  function improveMenu(open) {
    const m = menu, b = improveBtn;
    if (open) {
      const nl = MEASURES.find(x => x.id === 'nasolabial').bands;
      const item = (band, sub) => `<button role="menuitem" data-band="${band}">${SPARK}<span>${J.analysis.bands[band]}</span><small>${sub}</small></button>`;
      m.innerHTML = `<span class="menu-head">${S.improveLead}</span>`
        + item('female', fill(S.improveBand, { lo: nl.female[0], hi: nl.female[1] }))
        + item('male', fill(S.improveBand, { lo: nl.male[0], hi: nl.male[1] }))
        + item('general', S.improveGeneral);
    }
    m.hidden = !open; b.setAttribute('aria-expanded', open);
    if (open) m.querySelector('button').focus();
  }
  if (!landmarks) E.$('.improve-wrap').hidden = true;
  improveBtn.onclick = (e) => { e.stopPropagation(); improveMenu(menu.hidden); };
  menu.addEventListener('click', (e) => { const b = e.target.closest('[data-band]'); if (b) improve(b.dataset.band); });
  menu.addEventListener('keydown', (e) => {
    const items = [...menu.querySelectorAll('[role="menuitem"]')];
    const to = menuKey(e.key, items.indexOf(document.activeElement), items.length);
    if (to !== null) { e.preventDefault(); items[to].focus(); }
    if (e.key === 'Escape') { improveMenu(false); improveBtn.focus(); }
    if (e.key === 'Tab') improveMenu(false);
  });
  const closeOutside = (e) => { if (!menu.hidden && !e.target.closest?.('.improve-wrap')) improveMenu(false); };
  function improve(band) {
    rowBand = band;
    improveMenu(false);
    if (!landmarks) return;
    finishGlide();
    improveBtn.classList.add('busy');
    const mine = ++glide;
    presetGliding = false; syncPresets();
    setTimeout(() => {
      improveBtn.classList.remove('busy');
      if (mine !== glide) return;
      const res = idealValues(head.base, tools, landmarks, state.values, band);
      if (!res.changed) return;
      glideTo(res.values, 650, syncPresets, mine);
    }, 30);
  }
  function glideTo(to, total, after, mine = ++glide) {
    const from = state.values, t0 = performance.now(), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    gliding = true; pending = { to, after };
    saveEdits(to); // kept at once: a reload in the glide's 650 ms comes back with the values it is gliding to
    const tick = (now) => {
      if (mine !== glide) return;
      const e = glideEase(now - t0, calm, total);
      if (e < 1) { set({ ...state, values: glideAt(from, to, e) }); requestAnimationFrame(tick); return; }
      gliding = false; pending = null;
      set(commit({ ...state, values: to }));
      after?.();
    };
    requestAnimationFrame(tick);
  }

  /* Hazır stiller: the draft's preset buttons, presets.ts's values */
  const presetFrom = new Map();
  const PRESETS = usablePresets(tools).map(([k, vals]) => [k, J.editor.presets[k] ?? T.presets[k], vals]);
  E.$('#presets').innerHTML = PRESETS.map(([k, n]) => `<button type="button" data-preset="${k}" aria-pressed="false">${n}</button>`).join('');
  E.$('#presets').hidden = !PRESETS.length;
  E.$('#presets').addEventListener('click', (e) => {
    const b = e.target.closest('[data-preset]'); if (!b) return;
    finishGlide(); // a running İyileştir lands first, as its own undo step (main-rev1 on #485)
    const id = b.dataset.preset, vals = PRESETS.find((p) => p[0] === id)[2];
    const on = b.getAttribute('aria-pressed') === 'true', go = presetTarget(state.values, vals, on, presetFrom.get(id));
    byHand();
    if (go.from) presetFrom.set(id, go.from); else presetFrom.delete(id);
    b.classList.toggle('on', !on); b.setAttribute('aria-pressed', String(!on));
    presetGliding = true;
    glideTo(go.to, 380, () => { presetGliding = false; syncPresets(); });
  });
  function syncPresets() {
    if (presetGliding) return;
    for (const b of E.$('#presets').querySelectorAll('[data-preset]')) {
      const on = presetOn(state.values, PRESETS.find((p) => p[0] === b.dataset.preset)[2]);
      b.classList.toggle('on', on); b.setAttribute('aria-pressed', on);
    }
  }

  /* the ideal band on the shown row (ideal-band.ts) */
  let bandTimer = 0, lastMove = 0;
  const bandCache = new Map();
  function bandSoon() { lastMove = performance.now(); clearTimeout(bandTimer); bandTimer = window.setTimeout(drawBand, 160); }
  function drawBand() {
    if (!measureOf) return;
    if (performance.now() - lastMove < 140) return bandSoon();
    const shownId = shownRow(hoverId, openId);
    for (const tool of tools) {
      const r = rows.get(tool.id);
      if (tool.id !== shownId || !r) { r?.band(null, BAND_STEPS, TOTAL_ROWS); continue; }
      const key = `${tool.id}|${rowBand}|${JSON.stringify({ ...state.values, [tool.id]: 0 })}`;
      let score = bandCache.get(key);
      if (!score) { score = bandScores(tool, state.values, measureOf, rowBand); if (bandCache.size > 200) bandCache.clear(); bandCache.set(key, score); }
      r.band(pickBand(score, tool, state.values[tool.id] ?? 0), BAND_STEPS, TOTAL_ROWS);
    }
  }

  function set(next) {
    if (next === state) return;
    if (next.committed !== state.committed) saveEdits(next.committed);
    state = next;
    sync();
    apply();
  }
  function sync() {
    const shownId = shownRow(hoverId, openId);
    for (const tool of tools) rows.get(tool.id)?.sync(state.values[tool.id], tool.id === shownId);
    bandSoon();
    region.show(editing && !held.down ? tools.find((x) => x.id === shownId) ?? null : null);
    if (shownId) region.mark(state.values[shownId] ?? 0, hoverId && hoverId !== openId ? null : hoverEnd);
    const n = changes(state, tools).length;
    E.$('#undo').disabled = !canUndo(state);
    E.$('#reset-all').disabled = n === 0;
    peekBtn.disabled = peekDisabled(n);
    syncPresets();
    if (peekBtn.disabled) peekEvent("disabled");
  }

  if (check === "ok") renderTools();
  else E.$('#tools').innerHTML = `<p class="kicker">${check === "empty" ? T.toolsEmpty : T.toolsMismatch}</p>`;
  const tl = E.$('#tools');
  tl.addEventListener('click', (e) => {
    const row = e.target.closest('.tool'); if (!row) return;
    const tool = tools.find((x) => x.id === row.dataset.id);
    if (e.target.closest('.tool-head')) {
      openId = openId === tool.id && hoverId === null ? null : tool.id;
      if (openId && current !== tool.reference_view) show(tool.reference_view);
      sync();
    }
    const stepBtn = e.target.closest('.step');
    if (stepBtn && !stepBtn.disabled) { byHand(); set(setValue(state, tool, stepFrom(tool, state.values[tool.id] ?? 0, stepBtn.dataset.end === 'pos' ? 1 : -1))); }
    if (stepBtn?.disabled) { hoverEnd = null; sync(); }
    if (e.target.closest('.reset-one')) { byHand(); set(setValue(state, tool, tool.default)); }
  });
  tl.addEventListener('pointerdown', (e) => { if (e.target.matches('input')) { const id = e.target.closest('.tool').dataset.id; if (openId !== id) { openId = id; sync(); } } });
  tl.addEventListener('input', (e) => { const tool = tools.find((x) => x.id === e.target.closest('.tool').dataset.id); byHand(); set(preview(state, tool, e.target.valueAsNumber)); });
  tl.addEventListener('change', (e) => { if (e.target.matches('input')) set(commit(state)); });
  tl.addEventListener('pointerover', (e) => {
    if (e.pointerType !== 'mouse') return;
    const row = e.target.closest('.tool'), stepBtn = e.target.closest('.step');
    if (row) hover(row.dataset.id);
    const end = stepBtn && !stepBtn.disabled ? stepBtn.dataset.end : null;
    if (end !== hoverEnd) { hoverEnd = end; sync(); }
  });
  tl.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { hoverEnd = null; hover(null); } });
  E.$('#undo').addEventListener('click', () => { byHand(); set(undo(state)); });
  E.$('#reset-all').addEventListener('click', () => { byHand(); set(reset(state, tools)); });
  E.$('#compare').addEventListener('click', () => setMode(matchMedia('(max-width: 860px)').matches ? 'curtain' : 'side'));

  /* the views bar: tool-panel.html renderViews / moveGhost in editing, compare.html tabs() in comparing */
  let hoverBack = null;
  const here = () => ({ ...views.views[0], position: mmOf(viewer.camera.position), target: mmOf(viewer.controls.target), up: viewer.camera.up.toArray() });
  function renderViews() {
    const box = E.$('#views');
    if (!box.children.length) box.innerHTML = '<span class="ghost" aria-hidden="true"></span>' +
      Object.entries(S.views).map(([id, label]) => `<button type="button" data-view="${id}">${label}</button>`).join('');
    for (const b of box.querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.view === current);
    C.$('#views').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === current));
  }
  function moveGhost(b) {
    const g = E.$('#views .ghost');
    if (!b) { g.classList.remove('on'); return; }
    g.style.width = b.offsetWidth + 'px'; g.style.transform = `translateX(${b.offsetLeft}px)`;
    g.classList.add('on');
  }
  const previewView = (id) => { hoverBack ??= here(); const v = views.views.find((x) => x.id === id); if (v) viewer.flyTo(v); };
  const leaveViews = () => { if (hoverBack) { viewer.flyTo(hoverBack, 420, true); hoverBack = null; } };
  tabs(C.$('#views'), Object.entries(S.views), current, (v) => { hoverBack = null; show(v); });
  C.$('#views').addEventListener('pointerover', (e) => { const b = e.target.closest('button'); if (b && e.pointerType === 'mouse') previewView(b.dataset.id); });
  C.$('#views').addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') leaveViews(); });
  renderViews();
  const vb = E.$('#views');
  vb.addEventListener('pointerover', (e) => { const b = e.target.closest('button'); if (!b || e.pointerType !== 'mouse') return; moveGhost(b); previewView(b.dataset.view); });
  vb.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'mouse') return; moveGhost(null); leaveViews(); });
  vb.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; hoverBack = null; show(b.dataset.view); });

  /* compare: the analysis panel (compare.html renderPanel with measure.ts's rows) */
  const lines = landmarks && measureLines(viewer, head.mesh, landmarks, views.fov_deg, () => ({ before: head.base, after: out }));
  let band = "general", focus = null, back;
  const ICON = {
    ok: '<svg viewBox="0 0 16 16"><path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    warn: '<svg viewBox="0 0 16 16"><path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>',
  };
  const nf = (v, d = 1) => Math.abs(v).toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d });
  const sgn = v => v < 0 ? '−' : '';
  const fmtM = (m, v) => m.unit === 'deg' ? `${Math.round(v)}°` : m.unit === 'mm' ? `${sgn(v)}${nf(v)} mm` : nf(v, 2);
  const fmtBand = (m, [a, b]) => m.unit === 'deg' ? `${a}–${b}°` : m.unit === 'mm' ? `${sgn(a)}${nf(a, 0)} ile ${sgn(b)}${nf(b, 0)} mm` : `${nf(a, 2)}–${nf(b, 2)}`;
  function renderPanel() {
    const S = J, $ = C.$;
    if (!landmarks) { $('#list').innerHTML = ''; return; }
    const changed = changes(state, tools);
    if (!changed.length) {
      $('#list').innerHTML = `<div class="empty"><p class="body">${S.compare.noChange}</p><a class="btn" href="tool-panel.html">${S.compare.backToEdit}</a></div>`;
    }
    const p0 = pointsAt(landmarks, head.base), p1 = pointsAt(landmarks, out), rowsA = analyse(p0, p1, band);
    let html = '';
    for (const r of rowsA) {
      const m = MEASURES.find((x) => x.id === r.id), [lo, hi] = r.range, b = r.before, a = r.after;
      const ok = r.inBand;
      const span = hi - lo, d0 = Math.min(lo - span * 1.5, a, b), d1 = Math.max(hi + span * 1.5, a, b), pc = v => (v - d0) / (d1 - d0) * 100;
      let note = '';
      if (r.note) note = `<p class="note">${ICON.warn}${S.analysis.notes[r.note]}</p>`;
      html += `<div class="measure" data-id="${m.id}">
      <div class="top"><span>${ok ? ICON.ok : ''}</span><span class="name">${S.analysis.measures[m.id]}</span><span class="vals">${fmtM(m, b)} → <b>${fmtM(m, a)}</b></span></div>
      <div class="track" aria-hidden="true"><span class="base"></span><span class="band" style="left:${pc(lo)}%;width:${pc(hi) - pc(lo)}%"></span>
        <span class="mk before" style="left:${pc(b)}%"></span><span class="mk after" style="left:${pc(a)}%"></span></div>
      <p class="ideal" style="margin-top:0;margin-bottom:0">${fill(S.analysis.ideal, { range: fmtBand(m, [lo, hi]) })}</p>${note}
    </div>`;
    }
    const raw = RAW.map((x) => [x.id, x.value(p0), x.value(p1)]).filter(([, b, a]) => b != null && a != null && Number.isFinite(b) && Number.isFinite(a));
    html += `<h3 class="kicker">${S.analysis.raw.title}</h3>` + raw.map(([id, b, a]) => `<div class="measure raw" data-id="${id}">
      <div class="top"><span class="name">${S.analysis.raw[id]}</span><span class="vals">${nf(b)} → <b>${nf(a)} mm</b></span></div></div>`).join('');
    if (changed.length) $('#list').innerHTML = html;
    const s = summary(rowsA);
    $('#sum-after').textContent = `${s.after} / ${s.total}`;
    $('#sum-text').innerHTML = `<span class="muted">${fill(S.analysis.beforeCount, { n: s.before })}</span>`;   // just "x / 8" and the original's count (MC, 6 Dec)
    C.$('#list').querySelectorAll('.measure[data-id]').forEach(el => el.classList.toggle('on', el.dataset.id === focus));
  }
  tabs(C.$('#bands'), Object.entries(J.analysis.bands), band, (b) => { band = b; renderPanel(); });
  // A focused row shows only its lines and flies to its view; losing the focus flies back to where it was.
  const viewOf = (id) => MEASURES.find((x) => x.id === id)?.view ?? RAW.find((x) => x.id === id)?.view;
  function setFocus(id) {
    focus = id;
    C.$('#list').querySelectorAll('.measure[data-id]').forEach(el => el.classList.toggle('on', el.dataset.id === id));
    lines?.focus(MEASURES.some((x) => x.id === id) ? id : null);
    if (id) { const want = viewOf(id); if (want && current !== want) { if (back === undefined) back = current; show(want); } }
    else if (back !== undefined) { if (back && back !== current) show(back); back = undefined; }
  }
  const list = C.$('#list');
  list.addEventListener('pointerover', (e) => { const r = e.target.closest('.measure[data-id]'); if (r && e.pointerType === 'mouse' && r.dataset.id !== focus) setFocus(r.dataset.id); });
  list.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') setFocus(null); });
  list.addEventListener('click', (e) => {
    const a = e.target.closest('a.btn'); if (a) { e.preventDefault(); setMode('single'); return; }
    const r = e.target.closest('.measure[data-id]'); if (r) setFocus(focus === r.dataset.id ? null : r.dataset.id);
  });
  function measure() { if (!editing) renderPanel(); }

  /* compare: toggles, mode tabs, labels and the curtain (compare.ts) */
  C.$('#t-measures').onchange = (e) => lines?.show(e.target.checked);
  C.$('#t-balance').onchange = (e) => { lines?.balance(e.target.checked); if (e.target.checked && current !== "right90") show("right90"); };
  C.$('#t-diff').onchange = (e) => setDiff(e.target.checked);
  if (!lines) for (const id of ['#t-measures', '#t-balance']) C.$(id).closest('.toggle').style.display = 'none';   // no landmarks.json: nothing to draw
  let mode = "single", split = 0.5;
  tabs(C.$('#mode'), [['side', I_SIDE + J.compare.sideBySide], ['curtain', I_CURTAIN + J.compare.curtain]], mode, (m) => setMode(m));
  const host = () => C.$('#canvas');
  function layout() {
    const $ = C.$, el = host();
    if (!el.isConnected) return;
    const W = el.clientWidth, H = el.clientHeight, stack = stacked(W, H);
    split = keepInside(split, W);
    $('#curtain').hidden = mode !== 'curtain';
    const off = el.offsetLeft, top = el.offsetTop;
    // The chips sit under the top row of controls, however many lines it wraps to.
    const below = Math.max(84, $('.controls').getBoundingClientRect().bottom - el.parentElement.getBoundingClientRect().top - top + 16);
    if (mode === 'side') {
      Object.assign($('#l-before').style, { left: off + 16 + 'px', top: top + below + 'px', right: '' });
      Object.assign($('#l-after').style, { left: off + (stack ? 0 : W / 2) + 16 + 'px', top: top + (stack ? H / 2 + 16 : below) + 'px', right: '' });
    } else {
      Object.assign($('#l-before').style, { left: off + 16 + 'px', top: top + below + 'px', right: '' });
      Object.assign($('#l-after').style, { left: '', right: (el.parentElement.clientWidth - off - W) + 16 + 'px', top: top + below + 'px' });
      $('#curtain').style.left = off + W * split + 'px';
    }
    const knob = $('#knob');
    knob.setAttribute('aria-valuenow', String(Math.round(split * 100)));
    lines?.set(mode, split);
    viewer.setCompare(mode, split);
  }
  const fit = new ResizeObserver(() => layout());
  fit.observe(C.$('#canvas'));
  const knob = C.$('#knob');
  knob.setAttribute('aria-label', T.curtain);
  knob.addEventListener('pointerdown', (e) => {
    e.preventDefault(); knob.setPointerCapture(e.pointerId);
    const move = (ev) => { const rr = host().getBoundingClientRect(); split = splitAt(ev.clientX, rr.left, rr.width); layout(); };
    knob.addEventListener('pointermove', move);
    knob.addEventListener('pointerup', () => knob.removeEventListener('pointermove', move), { once: true });
  });
  knob.addEventListener('keydown', (e) => { const next = splitKey(split, e.key, e.shiftKey); if (next === null) return; e.preventDefault(); split = next; layout(); });
  C.$('#back').addEventListener('click', (e) => { e.preventDefault(); setMode('single'); E.$('#compare').focus(); });
  C.$('#back').href = location.pathname;
  C.$('#open-export').onclick = () => openExport(deps, false);
  C.$('#open-sheet').onclick = () => openExport(deps, true);
  const deps = { jobId, changes: () => changes(state, tools), lines: () => sheetChanges(changes(state, tools), tools), makeSheet: () => makeSheet() };
  function makeSheet() {
    region.show(null);
    try {
      const after = applyTools(head.base, tools, state.values, out);
      return drawSheet(viewer, views.views, head.base, after, { caseId: jobId.slice(0, 8), date: new Date(), band,
        changes: sheetChanges(changes(state, tools), tools),
        rows: landmarks ? analyse(pointsAt(landmarks, head.base), pointsAt(landmarks, after), band) : [] });
    } finally { sync(); }
  }
  // The compare draft's top bar: "Düzenle" goes back to editing.
  nav(C.$('.topbar'), { photos: "/fotograflar", edit: location.pathname }, (href) => href === "/fotograflar" ? ctx.go(href) : setMode('single'), ctx.restartAll);
  chrome(C.$('.topbar'));   // after nav.js, as on the other drafted screens

  function setMode(next) {
    mode = next;
    editing = mode === "single";
    if (!editing) peekEvent("disabled");
    mount(editing ? "tool-panel" : "compare");
    (editing ? E : C).$('#canvas').prepend(viewer.el);
    // The tool outline, its arrows and the original line belong to editing; compare.css has no styles for them (QA, 6 Dec).
    viewer.el.querySelectorAll('svg.region, svg.orig-line').forEach((s) => { s.style.display = editing ? '' : 'none'; });
    if (editing && diff) { C.$('#t-diff').checked = false; setDiff(false); }
    C.$('#mode').querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === mode));
    sync();
    if (editing) { viewer.setCompare("single", split); lines?.set("single", split); }
    else { layout(); renderPanel(); }
    renderViews();
  }

  // Ctrl+Z is "Geri al" from the keyboard, except in a text field. O holds "Orijinal".
  const onKey = (e) => {
    if (!viewer.el.isConnected || document.querySelector("dialog[open], .sheet-view, .scrim:not([hidden])")) return;
    const field = fieldOf(document.activeElement);
    if (editing && isPeekKey(e, field)) { e.preventDefault(); peekEvent("press", "o"); return; }
    if (editing && e.key === 'Escape' && !menu.hidden) { improveMenu(false); improveBtn.focus(); return; }
    if (!canUndo(state) || !isUndoKey(e, field)) return;
    e.preventDefault(); byHand(); set(undo(state));
  };
  const onKeyUp = (e) => { if (endsHold(held, e.key)) peekEvent("keyup"); };
  const onBlur = () => peekEvent("blur");
  document.addEventListener("keydown", onKey);
  document.addEventListener("click", closeOutside);
  document.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);

  setMode("single");
  show("front", false);
  if (saved) draw();
  return {
    dispose() {
      glide++; document.removeEventListener("click", closeOutside);
      document.removeEventListener("keydown", onKey); document.removeEventListener("keyup", onKeyUp); window.removeEventListener("blur", onBlur);
      cancelAnimationFrame(peekFrame); clearTimeout(tipTimer); clearTimeout(bandTimer); cancelAnimationFrame(frame); clearTimeout(intent); fit.disconnect();
      lines?.dispose(); orig?.dispose(); region.dispose(); viewer.dispose();
    },
  };
}

function fieldOf(a) {
  if (!a) return "";
  if (a.isContentEditable) return "editable";
  return a instanceof HTMLInputElement ? `input:${a.type}` : a.tagName.toLowerCase();
}
const mmOf = (v) => [v.x * 1000, v.y * 1000, v.z * 1000];
