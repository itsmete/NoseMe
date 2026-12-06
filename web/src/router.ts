// Each screen has its own address (MC, 6 Dec: "normal url"), so the address bar says where the person is and the
// browser's back button works. The API serves the app at these paths too (api app.py APP_PAGES).
export type Page = "home" | "capture" | "upload" | "progress" | "editor";

export const PATHS: Record<Page, string> = {
  home: "/",
  capture: "/cek",
  upload: "/fotograflar",
  progress: "/model",
  editor: "/duzenle",
};

/** The screen an address names, or null for any other path. A trailing slash is the same address. */
export function pageOf(path: string): Page | null {
  const p = path.replace(/\/+$/, "") || "/";
  return (Object.keys(PATHS) as Page[]).find((k) => PATHS[k] === p) ?? null;
}

/** A move the app makes itself (a step link in the top bar): a new entry, then the same path as the back button. */
export function go(page: Page): void {
  history.pushState(null, "", PATHS[page]);
  dispatchEvent(new PopStateEvent("popstate"));
}

/**
 * Puts `page` in the address bar: a new history entry for a move, the same entry on start and on a redirect, so
 * the back button never lands on a screen the app skipped. Home keeps its "#how".
 */
export function mark(page: Page, replace: boolean): void {
  const path = PATHS[page];
  if (pageOf(location.pathname) === page) return;
  const url = path + (page === "home" ? location.hash : "");
  if (replace) history.replaceState(null, "", url);
  else history.pushState(null, "", url);
}
