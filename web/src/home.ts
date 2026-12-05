// Home (MC's draft in #185): the promise, one start call, three facts, how it works, privacy. The head comes from the
// API (docs/API.md 3.7, decision 20) and is drawn by home-head.ts, loaded on its own so this screen stays light.
import { h } from "./dom";
import { t } from "./strings";

const ARROW = '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9h11M10 4.5L14.5 9 10 13.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** The arrow disc of the start call: it waits on the left and slides to the right end on hover. */
const disc = () => { const s = h("span", { class: "go", "aria-hidden": "true" }); s.innerHTML = ARROW; return s; };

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
  const steps = H.steps.map((s, i) => h("li", {}, h("span", { class: "n" }, `0${i + 1}`),
    h("h3", { class: "h2" }, s.title), h("p", { class: "mid" }, s.text)));
  root.replaceChildren(h("div", { class: "home" },
    h("header", { class: "topbar" }, h("span", { class: "brand" }, t.title), h("span", { class: "grow" }),
      h("a", { class: "link", href: "#how" }, H.how)),
    h("section", { class: "hero" },
      h("div", { class: "copy" }, title, h("p", { class: "lead rise" }, H.lead),
        h("div", { class: "acts rise" }, h("button", { type: "button", class: "btn btn-cta", onclick: start }, disc(), h("span", { class: "label" }, H.start))),
        facts),
      stage),
    h("section", { class: "how", id: "how" }, h("h2", { class: "h1" }, H.how), h("ol", {}, ...steps)),
    h("section", { class: "trust" },
      h("div", {}, h("h2", { class: "h2" }, H.privacyTitle), h("p", {}, H.privacy)),
      h("div", {}, h("p", { class: "small muted" }, H.disclaimer)))));
  let stop = () => {};
  let gone = false;
  import("./home-head").then((m) => { if (!gone) stop = m.showHead(stage); }).catch(() => stage.remove());
  return () => { gone = true; stop(); };
}
