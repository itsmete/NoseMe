// A small element builder, so screens stay plain TypeScript without a framework. Text is set as text, never HTML.
type Attrs = Record<string, string | boolean | ((e: Event) => void)>;

export function h(tag: string, attrs: Attrs = {}, ...kids: (Node | string | null | false)[]): HTMLElement {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false) el.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) el.append(kid);
  return el;
}

/**
 * A running time with its colon and comma in `.sep` spans: the digits keep tabular widths so the clock does not
 * jitter, but this font's tabular colon and comma are wide, so they go back to normal widths (MC's fix on #153).
 */
export function narrowSeps(text: string): (Node | string)[] {
  return splitSeps(text).map((p) => (p.sep ? h("span", { class: "sep" }, p.text) : p.text));
}

/** The pieces of `text`, each colon and comma on its own. */
export function splitSeps(text: string): { text: string; sep: boolean }[] {
  return text.split(/([:,])/).filter(Boolean).map((p) => ({ text: p, sep: p === ":" || p === "," }));
}

/** Milliseconds as m:ss,t with a decimal comma (F18, DECISIONS row 18). Tenths are cut, not rounded, so the clock never runs ahead. */
export function clock(ms: number): string {
  const tenths = Math.floor(Math.max(0, ms) / 100);
  const s = Math.floor(tenths / 10);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")},${tenths % 10}`;
}
