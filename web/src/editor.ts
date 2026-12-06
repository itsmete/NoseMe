// Editor body (F5, F6, F8, F9, F10, F11): the viewer and one slider per tool, with undo and reset, and before
// and after side by side or under a curtain, with the same camera.
// The sliders change the model live; a drag is one undo step (editor-state.ts).
import { type CompareMode, keepInside, labelsShown, splitAt, splitKey } from "./compare";
import { legend, signedMove } from "./diffmap";
import { h } from "./dom";
import { analyse, type BandSet, type LandmarksFile, MEASURES, type MeasureId, pointsAt } from "./measure";
import { measureLines } from "./measure-lines";
import { origLine } from "./orig-line";
import { measurePanel } from "./measure-panel";
import { canUndo, changes, commit, type Change, type EditorState, initial, isUndoKey, preview, reset, restored, setValue, undo, type Values } from "./editor-state";
import { endsHold, HINT_MS, hold, type HoldKey, holdKeyOf, idle, isPeekKey, peekAt, peekDisabled, type Release, shownValues } from "./peek";
import { splitLevels, toolsCheck } from "./panel";
import { drawSheet, type SheetChange, sheetChanges } from "./sheet";
import { t } from "./strings";
import { toolRegion } from "./region";
import { type End, hoverDelay, shownRow, stepFrom, toolRow } from "./tool-row";
import { usablePresets, presetOn, presetTarget, type PresetId } from "./presets";
import { glideAt, glideEase, idealValues, measurer, menuKey, snapValues } from "./improve";
import { BAND_STEPS, bandScores, pickBand, TOTAL_ROWS } from "./ideal-band";
import { applyTools, computeNormals, weldGroups } from "./tools";
import type { Tool, ToolsFile, Vec3, View, ViewId, ViewsFile } from "./types";
import { createViewer, type Head } from "./viewer";

export interface Editor {
  el: HTMLElement;
  state(): EditorState;
  /** The changes list for the export (changes.schema.json). */
  changes(): Change[];
  /** Called on every switch between editing and the compare modes (the top bar follows it). */
  onMode(cb: (mode: CompareMode) => void): void;
  /** Adds a block to the panel that shows only while comparing (the Pafta / Dışa aktar footer). */
  addCompareBlock(block: HTMLElement): void;
  /** The changed tools by name and value, for the export sheet. */
  lines(): SheetChange[];
  /** Draws the Pafta (F17), always with the texture. */
  makeSheet(): HTMLCanvasElement;
  dispose(): void;
}

/** `jobId` names the case on the sheet (shortened) and keys the saved edits (DK U) in this tab's sessionStorage. */
export function createEditor(head: Head, toolsFile: ToolsFile, views: ViewsFile, landmarks: LandmarksFile | null = null, jobId = ""): Editor {
  const viewer = createViewer(head, views.fov_deg);
  const region = toolRegion(viewer, head.mesh); // the shown tool's region, hatched and outlined, while editing
  let editing = true;
  const viewButtons = new Map<ViewId, HTMLElement>();
  let current: ViewId | null = null; // the standard view on screen, null once the user turns the head

  function show(id: ViewId | null, fly = true) {
    const view = views.views.find((v) => v.id === id);
    if (view) fly ? viewer.flyTo(view) : viewer.setView(view);
    current = view ? view.id : null;
    for (const [vid, b] of viewButtons) b.setAttribute("aria-pressed", String(vid === current));
  }
  viewer.controls.addEventListener("start", () => show(null));
  const check = toolsCheck(head.base.length / 3, toolsFile);
  const tools = check === "ok" ? toolsFile.tools : [];
  viewer.limitNormals(tools.flatMap((x) => x.indices)); // only the nose moves: its normals alone (design #416)
  // Every tool's value, kept across a reload in this tab (DK U): read once at open, written on every commit.
  const editsKey = jobId && `noseme.edits.${jobId}`;
  function loadEdits(): Values | null {
    try { const raw = editsKey && sessionStorage.getItem(editsKey); return raw ? JSON.parse(raw) as Values : null; }
    catch { return null; }
  }
  function saveEdits(values: Values) {
    try { if (editsKey) sessionStorage.setItem(editsKey, JSON.stringify(values)); } catch { /* full or blocked: just not kept */ }
  }
  const saved = loadEdits();
  // The ideal band (design #394): the measurer behind it, and the band set İyileştir last asked for.
  const measureOf = landmarks ? measurer(head.base, tools, landmarks) : null;
  let rowBand: BandSet = "general";
  let state = saved ? restored(tools, saved) : initial(tools);
  // Clickable arrows on the nose (design #394): a press steps the shown tool one step that way; held, it keeps
  // stepping; the whole press is one undo step. The head does not turn meanwhile.
  let pressFrom: EditorState | null = null;
  region.onPress({
    start: () => { byHand(); viewer.controls.enabled = false; pressFrom = state; },
    step: (end) => {
      const tool = tools.find((x) => x.id === shownRow(hoverId, openId));
      if (tool) set(preview(state, tool, stepFrom(tool, state.values[tool.id] ?? 0, end === "pos" ? 1 : -1)));
    },
    end: () => { viewer.controls.enabled = true; if (pressFrom && state !== pressFrom) set(commit(state)); pressFrom = null; },
  });
  const out = applyTools(head.base, tools, state.values, new Float64Array(head.base.length)); // the edited head, mm

  // Slider events come faster than the screen; apply the tools at most once per frame.
  let frame = 0;
  const apply = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      applyTools(head.base, tools, state.values, out);
      draw();
      if (diff) paintDiff();
      measure(true);
    });
  };

  // "Orijinal" (design #307): while held, the shown values ease to 0 (peek.ts). The sliders and undo never change.
  const peekBtn = h("button", { type: "button", class: "peek", "aria-pressed": "false", "aria-describedby": "peek-tip", disabled: true },
    icon(EYE_ICON), t.peek, h("kbd", { "aria-hidden": "true" }, "O")) as HTMLButtonElement;
  const peekTip = h("span", { class: "peek-tip", id: "peek-tip", role: "status" }, t.peekHint);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const peekOut = new Float64Array(head.base.length);
  let held = idle, peek = 0, peekFrom = 0, peekTo = 0, peekT0 = 0, peekFrame = 0, tipTimer = 0;
  /** The edited head, or with a peek, the head with every value × (1 − peek). Editor only: compare shows the original. */
  function draw() {
    viewer.setPositions(peek ? applyTools(head.base, tools, shownValues(state.values, peek), peekOut) : out);
  }
  function stepPeek() {
    peek = peekAt(peekFrom, peekTo, performance.now() - peekT0, reduced.matches);
    draw();
    peekFrame = peek === peekTo ? 0 : requestAnimationFrame(stepPeek);
  }
  function peekEvent(ev: "press" | Release, key: HoldKey | null = null) {
    const next = hold(held, ev, performance.now(), peekBtn.disabled, key);
    if (next.hint) {
      clearTimeout(tipTimer);
      peekTip.classList.add("on");
      tipTimer = window.setTimeout(() => peekTip.classList.remove("on"), HINT_MS);
    }
    const changed = next.hold.down !== held.down;
    held = next.hold;
    if (!changed) return;
    peekFrom = peek;
    peekTo = held.down ? 1 : 0;
    peekT0 = performance.now();
    peekBtn.setAttribute("aria-pressed", String(held.down));
    viewer.el.classList.toggle("peeking", held.down);
    sync(); // no hatching on the original
    cancelAnimationFrame(peekFrame);
    stepPeek();
  }
  peekBtn.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    try { peekBtn.setPointerCapture(e.pointerId); } catch { /* the pointer is gone already */ }
    peekEvent("press");
  });
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"] as const) peekBtn.addEventListener(ev, () => peekEvent(ev));
  peekBtn.addEventListener("contextmenu", (e) => e.preventDefault()); // a long press on a phone must not open the menu
  const activates = (e: KeyboardEvent) => e.key === " " || e.key === "Enter";
  peekBtn.addEventListener("keydown", (e) => { if (activates(e)) { e.preventDefault(); if (!e.repeat) peekEvent("press", holdKeyOf(e.key)); } });
  peekBtn.addEventListener("keyup", (e) => { if (activates(e)) e.preventDefault(); }); // the release is onKeyUp, wherever the focus went
  peekBtn.addEventListener("blur", () => peekEvent("blur")); // focus left the button mid-hold (Tab with Space down)
  // "Orijinal çizgi" (design #394): its own switch beside Orijinal görüntü; the dashed original profile from the side.
  const orig = landmarks ? origLine(viewer, head.mesh, head.base, landmarks, () => changes(state, tools).length > 0) : null;
  const lineSw = orig ? h("label", { class: "line-sw" },
    h("input", { type: "checkbox", checked: orig.on, onchange: (e) => orig.set((e.target as HTMLInputElement).checked) }),
    h("span", { class: "sw", "aria-hidden": "true" }), t.origLine) : null;
  lineSw?.insertAdjacentHTML("afterbegin", LINE_ICON); // fixed markup from this file
  const peekWrap = h("div", { class: "peek-wrap" }, peekBtn, lineSw, peekTip);
  viewer.el.append(peekWrap);

  // Difference map (F16): off by default; while on, it follows every slider move.
  let diff: { normals: Float32Array; moves: Float32Array } | null = null; // the signed move of each vertex in mm
  const diffLegend = legend(); // shown with the class "on", so it can rise in and out (design #275)
  function paintDiff() {
    viewer.setDiff(signedMove(head.base, out, diff!.normals, diff!.moves));
  }
  const diffToggle = toggle(t.diffMap, false, (on) => {
    if (!on) {
      diff = null;
      viewer.setDiff(null);
    } else {
      const n = head.base.length / 3;
      const index = head.mesh.geometry.index?.array ?? Uint32Array.from({ length: n }, (_, i) => i);
      diff = { normals: computeNormals(head.base, index, weldGroups(head.base)), moves: new Float32Array(n) };
      applyTools(head.base, tools, state.values, out);
      paintDiff();
    }
    diffLegend.classList.toggle("on", !!diff);
  });

  // The tool panel of MC's draft (#186, drafts/tool-panel.html): the slider of the row under the pointer shows,
  // leaving the list falls back to the chosen one; buttons in a footer.
  const rows = new Map<string, ReturnType<typeof toolRow>>();
  let openId: string | null = null;
  let hoverId: string | null = null;
  let hoverEnd: End | null = null; // the step button under the pointer: only that end's arrow stays ink
  let intent = 0;
  const hover = (id: string | null) => {
    clearTimeout(intent);
    intent = window.setTimeout(() => { if (hoverId !== id) { hoverId = id; sync(); } }, hoverDelay(id));
  };
  const undoBtn = h("button", { type: "button", class: "ghost", onclick: () => { byHand(); set(undo(state)); } }, t.undo) as HTMLButtonElement;
  const resetBtn = h("button", { type: "button", class: "ghost", onclick: () => { byHand(); set(reset(state, tools)); } }, t.resetAll) as HTMLButtonElement;

  // İyileştir (DECISIONS row 30, design #332/#337): a menu of bands; the tools glide to idealValues in 650 ms as one
  // undo step. Only with landmarks.json.
  let glide = 0, gliding = false;
  const byHand = () => { // any change by hand stops a glide where it is, on the tools' grid (#345 review)
    glide++; presetGliding = false;
    if (gliding) { gliding = false; state = { ...state, values: snapValues(tools, state.values) }; }
  };
  const improveMenu = h("div", { class: "menu improve-menu", role: "menu", id: "improve-menu", hidden: true,
    onkeydown: (e) => {
      const k = e as KeyboardEvent, items = [...improveMenu.querySelectorAll<HTMLElement>("[role=menuitem]")];
      const to = menuKey(k.key, items.indexOf(document.activeElement as HTMLElement), items.length);
      if (to !== null) { k.preventDefault(); items[to]!.focus(); }
      if (k.key === "Escape") { openImprove(false); improveBtn.focus(); }
      if (k.key === "Tab") openImprove(false);
    } });
  const improveBtn = h("button", { type: "button", class: "improve", "aria-haspopup": "menu", "aria-expanded": "false", "aria-controls": "improve-menu",
    onclick: (e) => { e.stopPropagation(); openImprove(improveMenu.hidden !== false); } });
  improveBtn.innerHTML = SPARK; // fixed markup from this file
  improveBtn.append(t.improve);
  function openImprove(open: boolean) {
    if (open) {
      const nl = MEASURES.find((m) => m.id === "nasolabial")!.bands;
      const item = (band: BandSet, sub: string) => {
        const b = h("button", { role: "menuitem", onclick: () => improve(band) }, h("span", {}, t.bands[band]), h("small", {}, sub));
        b.insertAdjacentHTML("afterbegin", SPARK);
        return b;
      };
      improveMenu.replaceChildren(h("span", { class: "menu-head" }, t.improveLead),
        item("female", t.improveBand(...nl.female)), item("male", t.improveBand(...nl.male)), item("general", t.improveGeneral));
    }
    improveMenu.hidden = !open;
    improveBtn.setAttribute("aria-expanded", String(open));
    if (open) improveMenu.querySelector<HTMLElement>("button")?.focus();
  }
  const closeOutside = (e: Event) => { if (!improveMenu.hidden && !(e.target as Element).closest?.(".improve-wrap")) openImprove(false); };
  function improve(band: BandSet) {
    rowBand = band; // the ideal band follows the set last asked for
    openImprove(false);
    if (!landmarks) return;
    improveBtn.classList.add("busy");
    const mine = ++glide;
    presetGliding = false; // this glide replaces any preset's glide, which never lands now (#431 review)
    syncPresets();
    setTimeout(() => { // let the sparkle start before the search
      improveBtn.classList.remove("busy");
      if (mine !== glide) return;
      const r = idealValues(head.base, tools, landmarks, state.values, band);
      if (!r.changed) return; // nothing to move: no line under the title (MC via design #394)
      glideTo(r.values, 650, syncPresets, mine);
    }, 30);
  }
  /** The tools glide to `to` in `total` ms, one undo step at the end; a change by hand stops it where it is. */
  function glideTo(to: Record<string, number>, total: number, after?: () => void, mine = ++glide) {
    const from = state.values, t0 = performance.now(), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    gliding = true;
    const tick = (now: number) => {
      if (mine !== glide) return; // stopped by hand: the values stay where the glide was
      const e = glideEase(now - t0, calm, total);
      if (e < 1) { set({ ...state, values: glideAt(from, to, e) }); requestAnimationFrame(tick); return; }
      gliding = false;
      set(commit({ ...state, values: to })); // one undo step
      after?.();
    };
    requestAnimationFrame(tick);
  }

  // Hazır stiller (design #394): a press darkens the chip at once and glides its tools in 380 ms; pressed again, they
  // glide back to where they were. While a preset glides, the chips keep what the click set.
  let presetGliding = false;
  const presetFrom = new Map<PresetId, Record<string, number>>();
  const presetBtns = usablePresets(tools).map(([id, vals]) => {
    const b = h("button", { type: "button", "aria-pressed": "false", onclick: () => {
      const on = b.getAttribute("aria-pressed") === "true", go = presetTarget(state.values, vals, on, presetFrom.get(id));
      byHand();
      if (go.from) presetFrom.set(id, go.from); else presetFrom.delete(id);
      b.setAttribute("aria-pressed", String(!on));
      presetGliding = true;
      glideTo(go.to, 380, () => { presetGliding = false; syncPresets(); });
    } }, t.presets[id]) as HTMLButtonElement;
    return { b, vals };
  });
  function syncPresets() {
    if (presetGliding) return;
    for (const { b, vals } of presetBtns) b.setAttribute("aria-pressed", String(presetOn(state.values, vals)));
  }
  const compareBtn = h("button", { type: "button", class: "primary compare-btn", onclick: () => setMode("side") }, icon(COMPARE_ICON), t.toCompare);

  // The ideal band (design #394): only on the shown row, and only once nothing has moved for a moment, so a glide or
  // a drag never pays for it (MC, 6 Dec: the presets stuttered). Scores are kept per the other tools' values.
  let bandTimer = 0, lastMove = 0;
  const bandCache = new Map<string, number[]>();
  function bandSoon() {
    lastMove = performance.now();
    clearTimeout(bandTimer);
    bandTimer = window.setTimeout(drawBand, 160);
  }
  function drawBand() {
    if (!measureOf) return;
    if (performance.now() - lastMove < 140) return bandSoon();
    const shown = shownRow(hoverId, openId);
    for (const tool of tools) {
      const r = rows.get(tool.id);
      if (tool.id !== shown || !r) { r?.band(null, BAND_STEPS, TOTAL_ROWS); continue; }
      const key = `${tool.id}|${rowBand}|${JSON.stringify({ ...state.values, [tool.id]: 0 })}`; // its own value doesn't move its band
      let score = bandCache.get(key);
      if (!score) { score = bandScores(tool, state.values, measureOf, rowBand); if (bandCache.size > 200) bandCache.clear(); bandCache.set(key, score); }
      r.band(pickBand(score, tool, state.values[tool.id] ?? 0), BAND_STEPS, TOTAL_ROWS);
    }
  }

  /** Show a new state: the rows, the buttons and the model. */
  function set(next: EditorState) {
    if (next === state) return;
    if (next.committed !== state.committed) saveEdits(next.committed); // a step was recorded, not just a drag (DK U)
    state = next;
    sync();
    apply();
  }
  function sync() {
    const shown = shownRow(hoverId, openId);
    for (const tool of tools) rows.get(tool.id)?.sync(state.values[tool.id], tool.id === shown);
    bandSoon();
    region.show(editing && !held.down ? tools.find((x) => x.id === shown) ?? null : null);
    if (shown) region.mark(state.values[shown] ?? 0, hoverId && hoverId !== openId ? null : hoverEnd);
    const n = changes(state, tools).length;
    undoBtn.disabled = !canUndo(state);
    resetBtn.disabled = n === 0;
    peekBtn.disabled = peekDisabled(n);
    syncPresets();
    if (peekBtn.disabled) peekEvent("disabled"); // back to no change: the original is all there is
  }

  function row(tool: Tool): HTMLElement {
    const r = toolRow(tool, {
      // Opening a tool shows it from its reference view (F7), once, not on every move.
      open() {
        openId = openId === tool.id && hoverId === null ? null : tool.id;
        if (openId && current !== tool.reference_view) show(tool.reference_view);
        sync();
      },
      input: (v) => { byHand(); set(preview(state, tool, v)); },
      change: () => set(commit(state)),
      set: (v) => { byHand(); set(setValue(state, tool, v)); },
      end: (e) => { hoverEnd = e; sync(); },
    });
    rows.set(tool.id, r);
    r.el.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse") hover(tool.id); });
    // Grabbing a slider chooses its tool, so it stays when the pointer leaves the list.
    r.input.addEventListener("pointerdown", () => { if (openId !== tool.id) { openId = tool.id; sync(); } });
    return r.el;
  }

  const { core, extra } = splitLevels(tools);
  // The panel per mode (#367): editing shows the tools, comparing shows the analysis and its blocks (Pafta, export).
  const editOnly: HTMLElement[] = [], compareBlocks: HTMLElement[] = [];
  const body = check === "ok"
    ? [
      h("header", { class: "panel-head" },
        h("div", { class: "title-row" }, h("h2", {}, t.toolsTitle), landmarks ? h("div", { class: "improve-wrap" }, improveBtn, improveMenu) : null),
        presetBtns.length ? h("div", { class: "presets", role: "group", "aria-label": t.presetsTitle }, ...presetBtns.map((p) => p.b)) : null),
      h("div", { class: "tool-list", onpointerleave: (e) => { if ((e as PointerEvent).pointerType === "mouse") hover(null); } },
        h("p", { class: "kicker" }, t.coreTools), ...core.map(row),
        ...(extra.length ? [h("p", { class: "kicker" }, t.extraTools), ...extra.map(row)] : [])),
      h("footer", { class: "panel-foot" }, undoBtn, resetBtn, compareBtn),
    ]
    : [h("p", { class: "status warning", role: "status" }, check === "empty" ? t.toolsEmpty : t.toolsMismatch)];
  if (check === "ok") editOnly.push(...body.slice(0, 3));
  if (check === "ok") sync();
  if (saved) draw(); // F5 restored values into `out` already; the viewer still shows head.base until this (DK U review)

  // Aesthetic analysis (F15): only while comparing, and only with landmarks.json.
  const analysis = landmarks && measurePanel(landmarks, () => setMode("single"), focusMeasure);
  const lines = landmarks && measureLines(viewer, head.mesh, landmarks, views.fov_deg, () => ({ before: head.base, after: out }));
  // The toggles over the stage (drafts/compare.html): lines and balance only while comparing, the diff map always.
  const compareOnly = analysis && lines ? [
    toggle(t.measureLines, true, (on) => lines.show(on)),
    toggle(t.balance, false, (on) => {
      lines.balance(on);
      if (on && current !== "right90") show("right90"); // the balance lines are profile lines
    }),
  ] : [];
  const toggles = h("div", { class: "toggles" }, compareOnly[0] ?? null, diffToggle, compareOnly[1] ?? null);
  // A focused row shows only its lines and flies to its view; losing the focus flies back to where it was.
  let back: ViewId | null | undefined;
  function focusMeasure(id: MeasureId | null) {
    lines?.focus(id);
    if (id) {
      const want = MEASURES.find((m) => m.id === id)!.view;
      if (current !== want) { if (back === undefined) back = current; show(want); }
    } else if (back !== undefined) {
      if (back && back !== current) show(back);
      back = undefined;
    }
  }
  function measure(fresh = false) { // fresh: `out` already holds the edited head
    if (!analysis || analysis.el.hidden) return;
    analysis.update(head.base, fresh ? out : applyTools(head.base, tools, state.values, out), changes(state, tools).length > 0);
  }

  // Before and after (F8, F9). The labels and the curtain sit over the canvas, so a drag on them never turns the head.
  let mode: CompareMode = "single";
  let split = 0.5;
  // Before and after as small glass chips, text only (MC, 6 Dec, design #421).
  const tags = [h("span", { class: "tag before" }, t.before), h("span", { class: "tag after" }, t.after)];
  const handle = h("div", {
    class: "curtain", role: "slider", tabindex: "0", "aria-label": t.curtain, "aria-valuemin": "0", "aria-valuemax": "100",
  }, h("span", { class: "knob", "aria-hidden": "true" }));
  handle.firstElementChild!.innerHTML = // the knob's two chevrons, a fixed string
    '<svg viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 8l-5 5 5 5M16 8l5 5-5 5"/></svg>';
  handle.addEventListener("pointerdown", (e) => { handle.setPointerCapture(e.pointerId); drag(e); });
  handle.addEventListener("pointermove", (e) => { if (handle.hasPointerCapture(e.pointerId)) drag(e); });
  handle.addEventListener("keydown", (e) => {
    const next = splitKey(split, e.key, e.shiftKey);
    if (next === null) return;
    e.preventDefault();
    moveSplit(next);
  });
  function drag(e: PointerEvent) {
    const r = viewer.el.getBoundingClientRect();
    moveSplit(splitAt(e.clientX, r.left, r.width));
  }
  function moveSplit(next: number) {
    split = keepInside(next, viewer.el.clientWidth);
    const shown = labelsShown(mode, split, viewer.el.clientWidth); // a label never sits over the other side
    tags[0].hidden = !shown.before;
    tags[1].hidden = !shown.after;
    handle.style.left = `${split * 100}%`;
    handle.setAttribute("aria-valuenow", String(Math.round(split * 100)));
    lines?.set(mode, split);
    viewer.setCompare(mode, split);
  }
  const modeButtons = new Map<CompareMode, HTMLElement>();
  let modeCb: (mode: CompareMode) => void = () => {};
  function setMode(next: CompareMode) {
    if (next !== mode) queueMicrotask(() => modeCb(next));
    mode = next;
    editing = mode === "single";
    if (!editing) peekEvent("disabled"); // 'Orijinal' is editor-only (#307): compare already shows the original
    peekWrap.hidden = !editing;
    sync();
    viewer.el.dataset.compare = mode;
    for (const [m, b] of modeButtons) b.setAttribute("aria-pressed", String(m === mode));
    moveSplit(split);
    if (analysis) analysis.el.hidden = mode === "single";
    for (const el of compareOnly) el.hidden = mode === "single";
    backBtn.hidden = mode === "single";
    // The editor stage has only Orijinal and the views (#367): no compare tabs or diff map while editing.
    compareBar.hidden = editing;
    toggles.hidden = editing;
    const diffInput = diffToggle.querySelector("input");
    if (editing && diffInput?.checked) diffInput.click();
    for (const b of editOnly) b.hidden = !editing;
    for (const b of compareBlocks) b.hidden = editing;
    measure();
  }
  viewer.el.append(...tags, handle);
  const compareBar = h("div", { class: "tabs", role: "group", "aria-label": t.compare },
    ...([["side", t.sideBySide, SIDE_ICON], ["curtain", t.curtainMode, CURTAIN_ICON]] as const).map(([m, label, path]) => {
      const b = h("button", { type: "button", "aria-pressed": "false", onclick: () => setMode(m) }, icon(path), label);
      modeButtons.set(m, b);
      return b;
    }));
  // Back to the editor (#246): a glass pill with a back arrow, first in the stage's top row, only while comparing.
  const backBtn = h("button", { type: "button", class: "back", onclick: () => { setMode("single"); compareBtn.focus(); } }, icon(BACK_ICON, 1.8), t.backToEdit); // back where compare was opened
  setMode("single");

  // The view bar (drafts/tool-panel.html #367): hovering a view previews it, leaving the bar flies back to where the
  // camera was (420 ms), a click keeps it; a light pill glides under the pointer. Mouse only: touch just clicks.
  const ghost = h("span", { class: "ghost", "aria-hidden": "true" });
  let hoverBack: View | null = null; // the camera before the first hover, to fly back to
  const here = (): View => ({ ...views.views[0]!, position: mmOf(viewer.camera.position), target: mmOf(viewer.controls.target), up: viewer.camera.up.toArray() as Vec3 });
  const moveGhost = (b: HTMLElement | null) => {
    ghost.classList.toggle("on", !!b);
    if (b) { ghost.style.width = `${b.offsetWidth}px`; ghost.style.transform = `translateX(${b.offsetLeft}px)`; }
  };
  const viewBar = h("div", { class: "tabs views", role: "group", "aria-label": t.views,
    onpointerleave: (e) => {
      if ((e as PointerEvent).pointerType !== "mouse") return;
      moveGhost(null);
      if (hoverBack) { viewer.flyTo(hoverBack, 420, true); hoverBack = null; } // the zoom stays as it was (DK O)
    } },
    ghost,
    ...views.views.map((v) => {
      const b = h("button", { type: "button", "aria-pressed": "false", onclick: () => { hoverBack = null; show(v.id); },
        onpointerenter: (e) => {
          if ((e as PointerEvent).pointerType !== "mouse") return;
          moveGhost(b);
          hoverBack ??= here();
          viewer.flyTo(v);
        } }, v.label.tr);
      viewButtons.set(v.id, b);
      return b;
    }));
  show("front", false);

  // The before and after chips sit 16 px under the controls, which wrap to two rows on a narrow stage.
  const controls = h("div", { class: "controls" }, backBtn, compareBar, toggles);
  const stage = h("div", { class: "stage" }, controls, viewer.el, diffLegend, viewBar);
  // The before/after chips sit 16 px under the top row of controls, however many lines it wraps to (design #421);
  // when the toggles drop to the bottom (a narrow stage), under the mode tabs.
  const fit = new ResizeObserver(() => {
    const low = getComputedStyle(toggles).position === "absolute", rowH = low ? compareBar.offsetHeight + 32 : toggles.offsetTop + toggles.offsetHeight + 16;
    stage.style.setProperty("--controls-h", `${Math.max(84, rowH)}px`);
  });
  fit.observe(compareBar);
  fit.observe(toggles);
  fit.observe(stage); // the 600 px container query flips toggles to absolute without resizing it (main-rev2 #434)
  const el = h("section", { class: "editor" }, stage,
    h("div", { class: "panel" }, analysis?.el ?? null, ...body));
  // Ctrl+Z is "Geri al" from the keyboard, except in a text field, which keeps its own undo. O holds "Orijinal".
  const onKey = (e: KeyboardEvent) => {
    if (!el.isConnected || document.querySelector("dialog[open], .sheet-view")) return; // not behind a sheet (DK M)
    const field = fieldOf(document.activeElement);
    if (editing && isPeekKey(e, field)) { e.preventDefault(); peekEvent("press", "o"); return; }
    if (!canUndo(state) || !isUndoKey(e, field)) return;
    e.preventDefault();
    byHand();
    set(undo(state));
  };
  const onKeyUp = (e: KeyboardEvent) => { if (endsHold(held, e.key)) peekEvent("keyup"); }; // the key that pressed, anywhere
  const onBlur = () => peekEvent("blur"); // a release the page never hears about must not leave the original on
  document.addEventListener("keydown", onKey);
  document.addEventListener("click", closeOutside);
  document.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);
  return {
    el,
    state: () => state,
    changes: () => changes(state, tools),
    onMode: (cb) => { modeCb = cb; },
    lines: () => sheetChanges(changes(state, tools), tools),
    makeSheet() { // the hatch is taken off for the sheet and put back; the renders never show the diff map (viewer)
      region.show(null);
      try {
        const after = applyTools(head.base, tools, state.values, out), band = analysis?.band() ?? "general";
        return drawSheet(viewer, views.views, head.base, after, { caseId: jobId.slice(0, 8), date: new Date(), band,
          changes: sheetChanges(changes(state, tools), tools),
          rows: landmarks ? analyse(pointsAt(landmarks, head.base), pointsAt(landmarks, after), band) : [] });
      } finally {
        sync();
      }
    },
    addCompareBlock: (block) => { compareBlocks.push(block); block.hidden = editing; el.querySelector(".panel")!.append(block); },
    dispose() {
      glide++; document.removeEventListener("click", closeOutside);
      document.removeEventListener("keydown", onKey); document.removeEventListener("keyup", onKeyUp); window.removeEventListener("blur", onBlur);
      cancelAnimationFrame(peekFrame); clearTimeout(tipTimer); clearTimeout(bandTimer); cancelAnimationFrame(frame); clearTimeout(intent); fit.disconnect(); lines?.dispose(); orig?.dispose(); region.dispose(); viewer.dispose(); el.remove();
    },
  };
}

// The compare button's icon of the #186 draft: a frame split in two with arrows out. Fixed markup.
// The four-point sparkle AI tools use, a large star and a small one (design #332).
const SPARK = '<svg viewBox="0 0 18 18" fill="currentColor" aria-hidden="true"><path d="M7.5 2c.5 3.1 2 4.6 5.1 5.1-3.1.5-4.6 2-5.1 5.1-.5-3.1-2-4.6-5.1-5.1C5.5 6.6 7 5.1 7.5 2z"/><path d="M13.8 10.6c.25 1.5 1 2.25 2.5 2.5-1.5.25-2.25 1-2.5 2.5-.25-1.5-1-2.25-2.5-2.5 1.5-.25 2.25-1 2.5-2.5z"/></svg>';
const COMPARE_ICON = '<rect x="2" y="3" width="14" height="12" rx="2.5"/><path d="M9 1.5v15"/><path d="M5 7.5L3.8 9 5 10.5M13 7.5l1.2 1.5-1.2 1.5"/>';

// The mode tabs' icons (#186): two panes, or one pane with the curtain line.
const SIDE_ICON = '<rect x="1.8" y="3.5" width="6.2" height="11" rx="1.6"/><rect x="10" y="3.5" width="6.2" height="11" rx="1.6"/>';
const CURTAIN_ICON = '<rect x="1.8" y="3.5" width="14.4" height="11" rx="2"/><path d="M9 1.5v15M6.2 7.6L4.8 9l1.4 1.4M11.8 7.6L13.2 9l-1.4 1.4"/>';
// The eye of the #307 draft for "Orijinal".
const EYE_ICON = '<path d="M1.5 9s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5S1.5 9 1.5 9z"/><circle cx="9" cy="9" r="2.3"/>';
// The dashed nose of the draft's Orijinal çizgi switch.
const LINE_ICON = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-dasharray="2.5 2.5" aria-hidden="true"><path d="M5 2.5c1.5 3 4.5 6.5 7 9.5-1 .8-2.5 1-4 1.5"/></svg>';
const BACK_ICON = '<path d="M15 9H3.5M7.5 5L3.5 9l4 4"/>'; // the back arrow of the #246 draft
/** An 18 px line icon from fixed markup in this file, never data. */
function icon(paths: string, width = 1.6): SVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 18 18");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = `<g fill="none" stroke="currentColor" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round">${paths}</g>`;
  return svg;
}

/** The focused element as isUndoKey reads it: "input:text", "textarea", "editable", "button", ... */
function fieldOf(a: Element | null): string {
  if (!a) return "";
  if ((a as HTMLElement).isContentEditable) return "editable";
  return a instanceof HTMLInputElement ? `input:${a.type}` : a.tagName.toLowerCase();
}

/** A switch per components.css `.toggle`: a small track with a knob, its label next to it. */
function toggle(label: string, on: boolean, change: (on: boolean) => void): HTMLElement {
  const input = h("input", { type: "checkbox", role: "switch", onchange: () => change(input.checked) }) as HTMLInputElement;
  input.checked = on;
  return h("label", { class: "toggle" }, input, h("span", {}, label));
}

/** A position in meters (the scene) as mm (views.json). */
const mmOf = (v: { x: number; y: number; z: number }): Vec3 => [v.x * 1000, v.y * 1000, v.z * 1000];
