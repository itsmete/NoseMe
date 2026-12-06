// The state screens: web/design/drafts/states.html, MC's approved draft, in the app. BODY is the draft's <body> markup
// and draw() its script, unchanged but for where the state and its buttons come from: main.ts names the state and
// passes the actions (the draft's links went to its sibling files), and the strings are imported.
// @ts-nocheck: the draft's code as written.
/* eslint-disable */
import type { StateId, StateOptions } from "../state-screen";
import { chrome, openDelete } from "./chrome";
import { mountDraft } from "./page";
import S from "./strings.tr.json";

const BODY = `<header class="topbar">
  <a class="brand" href="home.html">NoseMe</a>
  <span style="flex:1"></span>
  <button class="link del" id="delete" hidden></button>
</header>
<main class="wrap" id="main" aria-live="polite"></main>`;

/** Shows state `id`; returns the cleanup. */
export function statePage(id: StateId, o: StateOptions & { onDelete?: () => void }): () => void {
  const m = mountDraft("states");
  const tpl = document.createElement("template");
  tpl.innerHTML = BODY;
  m.add(...tpl.content.childNodes);
  for (const a of document.querySelectorAll<HTMLAnchorElement>('a[href="home.html"]')) a.href = "/";
  draw(id, o);
  chrome(document.querySelector<HTMLElement>(".topbar")!);
  return () => m.done();
}

function draw(id, o) {
const $ = s => document.querySelector(s);
const fill = (t, p) => t.replace(/\{(\w+)\}/g, (_, k) => p[k]);

// Status is a shape: ring = nothing there, half disc = waiting, triangle = needs attention, check = done, diamond = failed.
const SHAPE = {
  ring: '<svg viewBox="0 0 56 56"><circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/></svg>',
  half: '<svg viewBox="0 0 56 56"><circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/><path d="M28 6a22 22 0 0 1 0 44z" fill="currentColor"/></svg>',
  triangle: '<svg viewBox="0 0 56 56"><path d="M28 7l23 41H5z" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round"/></svg>',
  check: '<svg viewBox="0 0 56 56"><circle cx="28" cy="28" r="22" fill="none" stroke="currentColor" stroke-width="4"/><path d="M18 29l7 7 13-14" fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  diamond: '<svg viewBox="0 0 56 56"><path d="M28 5l23 23-23 23L5 28z" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round"/></svg>',
};
// Which shape each state uses, where its button goes, and whether "delete my data" makes sense there.
const STATES = {
  notFound:   { shape: 'ring',     href: 'upload.html?state=empty', del: false },
  queueFull:  { shape: 'half',     href: 'processing.html',         del: true },   // no countdown (DECISIONS rows 18 and 22)
  offline:    { shape: 'triangle', href: null,                      del: true },
  deleted:    { shape: 'check',    href: 'home.html',               del: false },
  loadFailed: { shape: 'diamond',  href: 'processing.html',         del: true, failed: true, back: 'upload.html' },
};

// The app says which state and what its buttons do (main.ts); the draft's review link (?s=confirm) is not in the app.
const st = STATES[id] || STATES.notFound, T = { ...(S.states[id] || S.states.notFound), ...(o.text ? { text: o.text } : {}) };

$('#delete').textContent = S.app.deleteData;
$('#delete').hidden = !st.del || !o.onDelete;
$('#main').innerHTML = `
  <div class="mark ${st.failed ? 'failed' : ''}" aria-hidden="true">${SHAPE[st.shape]}</div>
  <h1 class="h1">${T.title}</h1>
  <p class="lead">${T.text}</p>
  ${T.waiting ? `<div class="wait"><span class="pulse"></span><span>${T.waiting}</span></div>` : ''}
  <div class="acts">
    ${st.back ? `<a class="btn" href="${st.back}">${S.processing.backToPhotos}</a>` : ''}
    ${st.href ? `<a class="btn btn-primary" href="${st.href}">${T.action}</a>` : `<button class="btn btn-primary" id="retry">${T.action}</button>`}
  </div>`;

// Queue full: the app retries by itself in the background, without a countdown on screen (rows 18 and 22).

/* ---------- delete confirmation: the same sheet, in place, on every screen with the top-bar link (sheets.js) ---------- */
$('#delete').onclick = () => openDelete($('#delete'), o.onDelete);
// The buttons run the app's actions: the primary one, and "Fotoğraflara dön" where the draft has it.
const primary = o.actions.find((a) => a.primary) ?? o.actions[o.actions.length - 1], second = o.actions.find((a) => a !== primary);
for (const el of $('#main').querySelectorAll('.acts > .btn')) el.addEventListener('click', (e) => { e.preventDefault(); (el.classList.contains('btn-primary') ? primary : second)?.run(); });
$('#main').querySelector('.btn-primary')?.focus();
}
