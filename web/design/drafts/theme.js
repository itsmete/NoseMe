// Drafts only: ?theme=dark, ?theme=light or ?theme=auto pins the theme for review and remembers it in this browser;
// auto follows the system (tokens.css). A page that pins itself (data-theme on <html>: the Pafta, the camera) keeps it.
(() => {
  try {
    const q = new URLSearchParams(location.search).get('theme');
    if (q) localStorage.setItem('noseme.theme', q);
    const v = localStorage.getItem('noseme.theme'), root = document.documentElement;
    if ((v === 'dark' || v === 'light') && !root.dataset.theme) root.dataset.theme = v;
  } catch {}
})();
