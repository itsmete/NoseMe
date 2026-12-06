// MC's approved drafts (web/design, 6 Dec) run in the app as they are: "kodu alıp FE ile birleştireceksin ... tek bit
// HTML kodu değiştirmeyeceksin". The CSS files beside this one are byte-for-byte copies of web/design/tokens.css,
// components.css and each draft page's <style>, and the markup comes from the drafts' own templates. While such a
// screen is shown, its CSS is the only CSS on the page (the app's style.css is switched off), and its elements sit
// straight in <body> with the draft's body classes, as in the draft file.
import components from "./components.css?raw";
import home from "./home.css?raw";
import processing from "./processing.css?raw";
import states from "./states.css?raw";
import toolPanel from "./tool-panel.css?raw";
import compare from "./compare.css?raw";
import tokens from "./tokens.css?raw";
import upload from "./upload.css?raw";

const PAGES = { upload: [tokens, components, upload], home: [tokens, components, home], processing: [tokens, components, processing], states: [tokens, components, states],
  "tool-panel": [tokens, components, toolPanel], compare: [tokens, components, compare] } as const;
export type DraftPage = keyof typeof PAGES;

export interface DraftMount {
  /** Puts elements into <body>, in the order given, before the app's own root. */
  add(...nodes: Node[]): void;
  /** Takes everything back out: the elements, the CSS, the body classes. */
  done(): void;
}

let current: { page: DraftPage; style: HTMLStyleElement } | null = null;

/** Shows a draft page's CSS (and only it) and returns where its elements go. One at a time. */
export function mountDraft(page: DraftPage, bodyClass = ""): DraftMount {
  const app = document.getElementById("app");
  const legacy = document.getElementById("legacy-css") as HTMLLinkElement | null;
  if (current?.page !== page) {
    current?.style.remove();
    const style = document.createElement("style");
    style.dataset.draft = page;
    style.textContent = PAGES[page].join("\n");
    document.head.append(style);
    current = { page, style };
  }
  if (legacy) legacy.disabled = true;
  if (app) app.hidden = true;
  document.body.className = bodyClass;
  const nodes: Node[] = [];
  return {
    add(...more) {
      nodes.push(...more);
      for (const n of more) document.body.insertBefore(n, app);
    },
    done() {
      for (const n of nodes) (n as ChildNode).remove();
      nodes.length = 0;
    },
  };
}

/** Back to the app's own look (a screen not drafted yet). */
export function leaveDraft(): void {
  current?.style.remove();
  current = null;
  document.body.className = "";
  const legacy = document.getElementById("legacy-css") as HTMLLinkElement | null;
  if (legacy) legacy.disabled = false;
  const app = document.getElementById("app");
  if (app) app.hidden = false;
}
