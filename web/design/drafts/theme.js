// The theme switch (MC, 6 Dec: "UI theme switche bağlı olsun"): a sun / moon button at the right end of the top bar.
// Until it is pressed the page follows the system (tokens.css); a press pins light or dark and is remembered in this
// browser. ?theme=dark, ?theme=light or ?theme=auto does the same from the address bar. A page that pins itself
// (data-theme on <html>: the Pafta, the camera screen) keeps its theme and shows no switch.
(() => {
  const root = document.documentElement, KEY = 'noseme.theme';
  const pinned = root.dataset.theme;
  const get = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
  const set = v => { try { v === 'auto' ? localStorage.removeItem(KEY) : localStorage.setItem(KEY, v); } catch {} };
  const q = new URLSearchParams(location.search).get('theme');
  if (q) set(q);
  if (!pinned && (get() === 'dark' || get() === 'light')) root.dataset.theme = get();
  if (pinned) return;
  const dark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  const MOON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M16.5 12.3A6.8 6.8 0 0 1 7.7 3.5a6.8 6.8 0 1 0 8.8 8.8z"/></svg>';
  const SUN = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="10" cy="10" r="3.6"/><path d="M10 1.8v2.1M10 16.1v2.1M1.8 10h2.1M16.1 10h2.1M4.2 4.2l1.5 1.5M14.3 14.3l1.5 1.5M4.2 15.8l1.5-1.5M14.3 5.7l1.5-1.5"/></svg>';
  addEventListener('DOMContentLoaded', async () => {
    const bar = document.querySelector('.topbar'); if (!bar) return;
    let L = { toDark: 'Koyu tema', toLight: 'Açık tema' };
    try { L = (await (await fetch('../strings.tr.json')).json()).app.theme || L; } catch {}
    const b = Object.assign(document.createElement('button'), { type: 'button', className: 'theme-btn' });
    const draw = () => { const d = dark(); b.innerHTML = d ? SUN : MOON; b.setAttribute('aria-label', d ? L.toLight : L.toDark); b.title = b.getAttribute('aria-label'); };
    b.onclick = () => { const next = dark() ? 'light' : 'dark'; root.dataset.theme = next; set(next); draw(); };
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
    draw(); bar.append(b);
  });
})();
