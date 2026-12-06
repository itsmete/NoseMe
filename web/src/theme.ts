// Pages that keep the light tokens whatever the theme (design #392, tokens.css): the Pafta is paper, and the camera
// screen is dark either way with its own colours. While one is open the root carries data-theme="light".
let pins = 0;
let before: string | undefined;

/** Pins the light theme until the returned function is called (once; nested pins wait for the last). */
export function pinLight(root: HTMLElement = document.documentElement): () => void {
  if (pins++ === 0) { before = root.dataset.theme; root.dataset.theme = "light"; }
  let done = false;
  return () => {
    if (done) return;
    done = true;
    if (--pins > 0) return;
    if (before === undefined) delete root.dataset.theme;
    else root.dataset.theme = before;
  };
}

// The theme switch (design #399, drafts/theme.js): a sun / moon button at the right end of every top bar. Until it is
// pressed the page follows the system (tokens.css); a press pins light or dark, remembered in this browser only.
const KEY = "noseme.theme";
type Theme = "light" | "dark";

/** The kept choice, or null to follow the system. Storage that throws (private mode) counts as no choice. */
export function savedTheme(store: Pick<Storage, "getItem"> | null = globalThis.localStorage ?? null): Theme | null {
  try { const v = store?.getItem(KEY); return v === "light" || v === "dark" ? v : null; } catch { return null; }
}

/** Puts the kept choice on the page at start. */
export function applySavedTheme(root: HTMLElement = document.documentElement): void {
  const v = savedTheme();
  if (v && pins === 0) root.dataset.theme = v;
}

/** The theme the page shows now: the pinned or chosen one, else the system's. */
export function isDark(root: HTMLElement = document.documentElement): boolean {
  return root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}

/** The other theme, which a press switches to. */
export const nextTheme = (dark: boolean): Theme => (dark ? "light" : "dark");

const MOON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M16.5 12.3A6.8 6.8 0 0 1 7.7 3.5a6.8 6.8 0 1 0 8.8 8.8z"/></svg>';
const SUN = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="3.6"/><path d="M10 1.8v2.1M10 16.1v2.1M1.8 10h2.1M16.1 10h2.1M4.2 4.2l1.5 1.5M14.3 14.3l1.5 1.5M4.2 15.8l1.5-1.5M14.3 5.7l1.5-1.5"/></svg>';

/** Draws one button for the theme shown now; its labels sit on the button itself. */
function drawButton(b: HTMLButtonElement) {
  const dark = isDark();
  b.innerHTML = dark ? SUN : MOON; // fixed markup
  b.setAttribute("aria-label", (dark ? b.dataset.toLight : b.dataset.toDark) ?? "");
  b.title = b.getAttribute("aria-label")!;
}
// One listener for the page, not one per top bar (#428 review): a system change redraws every switch on screen.
let listening = false;
function listenOnce() {
  if (listening || typeof matchMedia !== "function") return;
  listening = true;
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => document.querySelectorAll<HTMLButtonElement>(".theme-btn").forEach(drawButton));
}

/** The button: the moon in light, the sun in dark; its label says what a press does. */
export function themeButton(labels: { toDark: string; toLight: string }): HTMLButtonElement {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "theme-btn";
  b.dataset.key = "theme";
  b.dataset.toDark = labels.toDark;
  b.dataset.toLight = labels.toLight;
  b.onclick = () => {
    const next = nextTheme(isDark());
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(KEY, next); } catch { /* not kept: still switched for this page */ }
    drawButton(b);
  };
  listenOnce();
  drawButton(b);
  return b;
}
