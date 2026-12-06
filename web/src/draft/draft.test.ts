// The copies stay the drafts' own bytes: where web/design has the approved files (MC's design worktree), they match.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const here = (f: string) => readFileSync(new URL(`./${f}`, import.meta.url), "utf8");
const design = new URL("../../design/", import.meta.url);
const style = (html: string) => html.slice(html.indexOf("<style>\n") + 8, html.indexOf("</style>"));

describe.runIf(existsSync(new URL("drafts/upload.html", design)))("draft copies", () => {
  const from = (f: string) => readFileSync(new URL(f, design), "utf8");
  it.each(["tokens.css", "components.css", "strings.tr.json"])("%s is web/design's", (f) => expect(here(f)).toBe(from(f)));
  it.each(["upload", "home"])("%s.css is the draft page's <style>", (p) => expect(here(`${p}.css`)).toBe(style(from(`drafts/${p}.html`))));
});
