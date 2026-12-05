// Home (web/design/drafts/home.html): the promise, one start call, how it works, privacy. The head comes from the
// API (docs/API.md 3.7, decision 20) and is drawn by home-head.ts, loaded on its own so this screen stays light.
import { h } from "./dom";
import { t } from "./strings";

const ARROW = '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9h11M10 4.5L14.5 9 10 13.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const LOCK = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';

const svg = (markup: string) => { const s = h("span", { class: "go", "aria-hidden": "true" }); s.innerHTML = markup + markup; return s; };

/** Draws home into `root`; `start` opens the upload screen. Returns a cleanup that stops the head. */
export function homeScreen(root: HTMLElement, start: () => void): () => void {
  const H = t.home;
  const stage = h("div", { class: "stage3d", "aria-hidden": "true" });
  const words = H.title.split(" ").map((w, i) => {
    const inner = h("span", {}, w);
    inner.style.setProperty("--i", String(i));
    return h("span", { class: "w" }, inner);
  });
  const title = h("h1", { class: "display" });
  words.forEach((w, i) => title.append(...(i ? [" ", w] : [w])));
  const note = h("p", { class: "small mid note" });
  note.innerHTML = LOCK;
  note.append(h("span", {}, t.privacy));
  const steps = H.steps.map((s, i) => h("li", {}, h("span", { class: "n" }, `0${i + 1}`),
    h("h3", { class: "h2" }, s.title), h("p", { class: "body mid" }, s.text)));
  root.replaceChildren(h("div", { class: "home" },
    h("header", { class: "topbar" }, h("span", { class: "brand" }, t.title), h("span", { class: "grow" }),
      h("a", { class: "link", href: "#how" }, H.how)),
    h("section", { class: "hero" },
      h("div", { class: "copy" }, h("p", { class: "kicker rise" }, H.kicker), title, h("p", { class: "lead rise" }, H.lead),
        h("div", { class: "acts rise" }, h("button", { type: "button", class: "btn btn-cta", onclick: start }, h("span", {}, H.start), svg(ARROW))),
        note),
      stage),
    h("ol", { class: "how", id: "how" }, h("h2", { class: "h1" }, H.how), ...steps),
    h("section", { class: "trust" },
      h("div", {}, h("h2", { class: "h2" }, H.privacyTitle), h("p", { class: "body" }, H.privacy)),
      h("div", {}, h("p", { class: "small muted" }, H.disclaimer)))));
  let stop = () => {};
  let gone = false;
  import("./home-head").then((m) => { if (!gone) stop = m.showHead(stage); }).catch(() => stage.remove());
  return () => { gone = true; stop(); };
}
