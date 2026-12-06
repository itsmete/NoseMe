// Home (MC's drafts in #185, #252): the promise, one start call, three facts, how it works as three rows with
// pictures of the demo head, two notes (a simulation; photos stay here) and a closing call. The head comes from the
// API (docs/API.md 3.7, decision 20) and is drawn by home-head.ts, loaded on its own so this screen stays light.
import { h } from "./dom";
import { t } from "./strings";
import { themeButton } from "./theme";
import { brand } from "./topbar";

const ARROW = '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9h11M10 4.5L14.5 9 10 13.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** The arrow disc of the start call: it waits on the left and slides to the right end on hover. */
const disc = () => { const s = h("span", { class: "go", "aria-hidden": "true" }); s.innerHTML = ARROW; return s; };
const cta = (label: string, go: () => void) =>
  h("button", { type: "button", class: "btn btn-cta", onclick: go }, disc(), h("span", { class: "label" }, label));

// The notes keep their shapes: a half disc for "a simulation, not a result", a screen for "stays on this computer".
const NOTE_IC = ['<svg viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="1.7"><circle cx="11" cy="11" r="8"/><path d="M11 3a8 8 0 0 1 0 16z" fill="currentColor" stroke="none"/></svg>',
  '<svg viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><rect x="3" y="5" width="16" height="11" rx="2"/><path d="M8 19h6M11 16v3"/></svg>'];

/** The step counter of how it works: "1 / 3". */
export const stepCount = (i: number, n: number) => `${i + 1} / ${n}`;

/** The title in two tones: the words up to the first comma in ink, the rest a step lighter (`soft`). */
export function titleTones(title: string): { word: string; soft: boolean }[] {
  const cut = title.indexOf(",") + 1;
  let at = 0;
  return title.split(" ").map((word) => {
    at += word.length + (at ? 1 : 0);
    return { word, soft: cut > 0 && at > cut };
  });
}

/** Draws home into `root`; `start` opens the upload screen. Returns a cleanup that stops the head. */
export function homeScreen(root: HTMLElement, start: () => void): () => void {
  const H = t.home;
  const stage = h("div", { class: "stage3d", "aria-hidden": "true" });
  const words = titleTones(H.title).map((w, i) => {
    const inner = h("span", {}, w.word);
    inner.style.setProperty("--i", String(i));
    return h("span", { class: w.soft ? "w soft" : "w" }, inner);
  });
  const title = h("h1", { class: "display" });
  words.forEach((w, i) => title.append(...(i ? [" ", w] : [w])));
  const facts = h("ul", { class: "facts rise" }, ...H.facts.map((f) => h("li", {}, h("b", {}, f.value), h("span", {}, f.label))));
  const vis = H.steps.map(() => h("div", { class: "vis" }, h("span", { class: "wait" })));
  const walk = H.steps.map((s, i) => h("li", {},
    h("div", { class: "txt" }, h("span", { class: "step" }, stepCount(i, H.steps.length)), h("h3", {}, s.title),
      h("p", { class: "mid" }, s.text)),
    vis[i]!));
  const notes = H.notes.map((n, i) => {
    const ic = h("span", { class: "ic", "aria-hidden": "true" });
    ic.innerHTML = NOTE_IC[i] ?? "";
    return h("div", { class: "note" }, ic, h("div", {}, h("h3", { class: "h2" }, n.title), h("p", { class: "mid" }, n.text)));
  });
  let hero: HTMLElement;
  root.replaceChildren(h("div", { class: "home" },
    h("header", { class: "topbar" }, brand(), h("span", { class: "grow" }),
      h("a", { class: "link", href: "#how" }, H.how), themeButton(t.theme)),
    hero = h("section", { class: "hero" },
      h("div", { class: "copy" }, title, h("p", { class: "lead rise" }, H.lead),
        h("div", { class: "acts rise" }, cta(H.start, start)),
        facts),
      stage),
    h("section", { class: "how", id: "how", "aria-labelledby": "how-title" },
      h("div", { class: "how-head" }, h("p", { class: "kicker" }, H.how), h("h2", { class: "display", id: "how-title" }, H.howTitle)),
      h("ol", { class: "walk" }, ...walk)),
    h("section", { class: "notes" }, ...notes),
    h("section", { class: "closing" }, h("h2", {}, H.closing), cta(H.start, start))));
  // Each row rises into place once it is in sight; with reduced motion the CSS shows them at once.
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }), { threshold: 0.2 });
  walk.forEach((li) => io.observe(li));
  // Neither head.glb nor hero.png (both requests failed): no empty studio card; the text stands alone, centred (#755).
  const alone = () => { stage.remove(); hero.classList.add("alone"); };
  let stop = () => {};
  let gone = false;
  let later = 0, stopSteps = () => {};
  import("./home-head").then((m) => {
    if (gone) return;
    stop = m.showHead(stage, alone);
    // The step pictures come from the same demo head, drawn once after the hero is running (the draft waits 1,2 s).
    // "Öncesi" by name, not t.before: the demo on the home page keeps the word even where compare says "Orijinal".
    later = window.setTimeout(() => void m.drawSteps(vis, H.steps[0]!.tags ?? [], H.demoTool, "Öncesi", t.after)
      .then((f) => { if (gone) f(); else stopSteps = f; }), 1200);
  }).catch(alone);
  return () => { gone = true; clearTimeout(later); io.disconnect(); stop(); stopSteps(); };
}
