// A note from below (MC, 6 Dec: after "Verilerimi sil" the home page says so, no screen of its own): it rises in,
// stays 3 s, sinks away and goes. One at a time.
import { h } from "./dom";

const TICK = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>';
export const TOAST_MS = 3000;
/** The sink lasts .38 s in style.css; the element goes a little after. */
const OUT_MS = 450;

export function toast(text: string, hold = TOAST_MS): void {
  document.querySelector(".toast")?.remove();
  const el = h("div", { class: "toast", role: "status" });
  el.innerHTML = TICK; // fixed markup from this file
  el.append(text);
  document.body.append(el);
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add("on"))); // drawn once below, then it rises
  setTimeout(() => { el.classList.remove("on"); setTimeout(() => el.remove(), OUT_MS); }, hold);
}
