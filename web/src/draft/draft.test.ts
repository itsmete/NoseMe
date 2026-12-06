// The copies stay the drafts' own bytes. NOSEME_DESIGN names MC's design folder (web/design in the design worktree,
// where the approved drafts live); run with it after copying a newer draft.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const here = (f: string) => readFileSync(new URL(`./${f}`, import.meta.url), "utf8");
import { pathToFileURL } from "node:url";
const design = process.env.NOSEME_DESIGN ? pathToFileURL(process.env.NOSEME_DESIGN.replace(/\/?$/, "/")) : null;
const style = (html: string) => html.slice(html.indexOf("<style>\n") + 8, html.indexOf("</style>"));

describe.runIf(!!design && existsSync(new URL("drafts/upload.html", design!)))("draft copies", () => {
  const from = (f: string) => readFileSync(new URL(f, design!), "utf8");
  it.each(["tokens.css", "components.css", "strings.tr.json"])("%s is web/design's", (f) => expect(here(f)).toBe(from(f)));
  it.each(["upload", "home", "processing", "states", "tool-panel", "compare"])("%s.css is the draft page's <style>", (p) => expect(here(`${p}.css`)).toBe(style(from(`drafts/${p}.html`))));
});
