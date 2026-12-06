// The drafts' shared pieces (web/design/drafts/theme.js, nav.js, sheets.js), with their markup as written there. The
// app's logic stands where the drafts had page links or live.js: going to a screen, deleting, starting over.
import S from "./strings.tr.json";
import { isDark, nextTheme, savedTheme } from "../theme";

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
type Scrim = HTMLDivElement & { _closing?: number; trigger?: HTMLElement | null };

// theme.js: the NoseMe mark (MC, 6 Dec) before the name in every .brand.
const MARK = '<svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path transform="translate(-4 0)" d="M21.6 1.6C21 3.4 20.6 5.4 19.9 7.4C18.6 11 15.4 14.2 12 17.2C9.4 19.4 8.4 22.6 10.8 23C12.4 23.3 13.8 24 15.2 23.4C16.4 22.9 17.6 23.6 18.4 26.2" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/><path d="M23.5 16c.56 3.67 2.33 5.44 6 6-3.67.56-5.44 2.33-6 6-.56-3.67-2.33-5.44-6-6 3.67-.56 5.44-2.33 6-6z" fill="currentColor"/></svg>';
const MOON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M16.5 12.3A6.8 6.8 0 0 1 7.7 3.5a6.8 6.8 0 1 0 8.8 8.8z"/></svg>';
const SUN = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="3.6"/><path d="M10 1.8v2.1M10 16.1v2.1M1.8 10h2.1M16.1 10h2.1M4.2 4.2l1.5 1.5M14.3 14.3l1.5 1.5M4.2 15.8l1.5-1.5M14.3 5.7l1.5-1.5"/></svg>';

/** theme.js on one top bar: the mark in its .brand, and the sun / moon button at its end. */
export function chrome(bar: HTMLElement): void {
  bar.querySelectorAll(".brand").forEach((a) => { if (!a.querySelector(".mark")) a.insertAdjacentHTML("afterbegin", MARK); });
  if (document.documentElement.dataset.theme && !savedTheme() && pinnedByPage()) return; // a page that pins itself shows no switch
  const L = S.app.theme;
  const b = Object.assign(document.createElement("button"), { type: "button", className: "theme-btn" });
  const draw = () => { const d = isDark(); b.innerHTML = d ? SUN : MOON; b.setAttribute("aria-label", d ? L.toLight : L.toDark); b.title = b.getAttribute("aria-label")!; };
  b.onclick = () => { const next = nextTheme(isDark()); document.documentElement.dataset.theme = next; try { localStorage.setItem("noseme.theme", next); } catch { /* private mode */ } draw(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
  bar.append(b);
}
const pinnedByPage = () => false; // the drafted screens here never pin a theme (the Pafta and the camera do, elsewhere)

/** theme.js: after "Verilerimi sil", a toast from below for 3 s. */
export function deletedToast(): void {
  const t = document.createElement("div"); t.className = "toast"; t.setAttribute("role", "status");
  t.innerHTML = '<svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9.5l3.2 3.2L14 6"/></svg>';
  t.append(S.app.deletedToast); document.body.append(t);
  requestAnimationFrame(() => requestAnimationFrame(() => t.classList.add("on")));
  setTimeout(() => { t.classList.remove("on"); setTimeout(() => t.remove(), 500); }, 3000);
}

/**
 * nav.js: a step already passed becomes a link to its screen (the model step is a wait, so it has none), and "Baştan
 * başla" sits before "Verilerimi sil". `go` opens a step's screen; `restart` runs on the sheet's yes.
 */
export function nav(bar: HTMLElement, go: Partial<Record<keyof typeof S.app.steps, string>>, open: (href: string) => void, restart: () => Promise<string | null>): void {
  const steps = bar.querySelector<HTMLElement>("#steps");
  if (!steps) return;
  const keys = Object.keys(S.app.steps) as (keyof typeof S.app.steps)[];
  const lis = [...steps.children], cur = lis.findIndex((li) => li.hasAttribute("aria-current"));
  lis.forEach((li, i) => {
    const k = keys[i]!, href = go[k];
    if (i >= cur || !href || li.querySelector("a")) return;
    const a = document.createElement("a"); a.className = "go"; a.href = href;
    a.onclick = (e) => { e.preventDefault(); open(href); };
    a.append(...li.childNodes); li.append(a); li.classList.add("back");
  });
  const backs = steps.querySelectorAll("li.back"); backs.forEach((li, i) => li.classList.toggle("prev", i === backs.length - 1));
  const b = Object.assign(document.createElement("button"), { type: "button", className: "link restart", id: "restart", textContent: S.app.restart.label });
  b.setAttribute("aria-label", S.app.restart.label);
  (bar.querySelector("#delete") || bar.lastElementChild)!.before(b);
  b.onclick = () => openRestart(b, restart);
}

// sheets.js: close a .scrim with its exit motion (180 ms, components.css .scrim.out), then hide or remove it.
export function closeSheet(scrim: Scrim, { remove = false, then }: { remove?: boolean; then?: () => void } = {}): void {
  if (!scrim || scrim.hidden || scrim.classList.contains("out")) return;
  const done = () => { scrim.classList.remove("out"); if (remove) scrim.remove(); else scrim.hidden = true; then?.(); };
  if (still()) { done(); return; }
  scrim.classList.add("out");
  scrim._closing = window.setTimeout(done, 180);
}
/** Opening again while it closes: drop the pending close. */
export function keepOpen(scrim: Scrim): void { clearTimeout(scrim._closing); scrim.classList.remove("out"); scrim.hidden = false; }

function confirmSheet(html: string, trigger: HTMLElement | null, yes: () => void | Promise<string | null>): void {
  const sh = document.createElement("div") as Scrim; sh.className = "scrim"; sh.hidden = true;
  sh.innerHTML = html;
  document.body.append(sh);
  const close = (then?: () => void) => closeSheet(sh, { remove: true, then: () => { removeEventListener("keydown", esc); then ? then() : sh.trigger?.focus(); } });
  const esc = (e: KeyboardEvent) => { if (e.key === "Escape" && !sh.hidden) close(); };
  sh.addEventListener("click", (e) => { const t = e.target as HTMLElement; if (t === sh || t.closest("[data-no]")) close(); });
  addEventListener("keydown", esc);
  const yesBtn = sh.querySelector<HTMLButtonElement>("[data-yes]")!, err = sh.querySelector<HTMLElement>(".status.failed[role=alert]");
  yesBtn.onclick = async () => {
    if (!err) return close(() => void yes());
    // sheets.js: a failed delete keeps the sheet open with the server's words, and Sil can be pressed again.
    err.hidden = true; yesBtn.disabled = true;
    const failed = await yes();
    if (failed) { err.textContent = failed; err.hidden = false; yesBtn.disabled = false; return; }
    close(() => {});
  };
  sh.trigger = trigger; keepOpen(sh); sh.querySelector<HTMLElement>("[data-no]")!.focus();
}

/** sheets.js openDelete: the "Verilerimi sil" confirmation in place. `yes` deletes and moves on, or resolves to the
 *  server's message when the delete failed (the sheet then stays open). */
export function openDelete(trigger: HTMLElement | null, yes: () => Promise<string | null>): void {
  confirmSheet(`<div class="sheet" role="alertdialog" aria-modal="true" aria-labelledby="del-title" aria-describedby="del-text">
      <h2 class="h2" id="del-title">${S.app.deleteData}</h2>
      <p class="body" id="del-text" style="margin:var(--s-8) 0 0">${S.app.deleteConfirm}</p>
      <ul class="sheet-list">${[S.app.steps.photos, S.app.steps.model, S.sheet.changes].map(x => `<li>${x}</li>`).join('')}</ul>
      <p class="status failed" id="del-err" role="alert" hidden></p>
      <div class="sheet-foot"><button class="btn btn-quiet" data-no>${S.app.cancel}</button><button class="btn btn-primary" data-yes>${S.app.deleteDo}</button></div>
    </div>`, trigger, yes);
}

/** sheets.js openRestart: start over, asked first. `yes` lets the capture go and opens the first step. */
export function openRestart(trigger: HTMLElement | null, yes: () => Promise<string | null>): void {
  const R = S.app.restart;
  confirmSheet(`<div class="sheet" role="alertdialog" aria-modal="true" aria-labelledby="rs-title" aria-describedby="rs-text">
      <h2 class="h2" id="rs-title">${R.title}</h2>
      <p class="body" id="rs-text" style="margin:var(--s-8) 0 0">${R.text}</p>
      <p class="status failed" id="rs-err" role="alert" hidden></p>
      <div class="sheet-foot"><button class="btn btn-quiet" data-no>${S.app.cancel}</button><button class="btn btn-primary" data-yes>${R.do}</button></div>
    </div>`, trigger, yes);
}
