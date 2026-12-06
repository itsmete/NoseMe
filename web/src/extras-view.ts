// "İsteğe bağlı" as one grid (design #331, web/design/drafts/upload.html; DECISIONS rows 25 and 29): after the
// profiles and the video, each extra photo is a slot tile of its own (its picture, the angle QC measured as a chip,
// Kaldır), and the last tile adds more with the same two buttons as an empty slot. Nothing here asks for an angle.
import { h } from "./dom";
import { type Extra, extraStatus } from "./extras";
import { t } from "./strings";
import { SLOTS } from "./types";
import { pictureState } from "./heic";
import { busyIcon, poseSilhouette, statusIcon } from "./upload-view";

const PICT = '<rect x="3" y="4" width="16" height="14" rx="2.5"/><circle cx="8" cy="9" r="1.6"/><path d="M3.5 16l5-4.5 3.5 3 2.5-2 4 3.5"/>';
const PLUS = '<path d="M8 2.5v11M2.5 8h11"/>';
// The photo-from-below hint's up arrow (#279 draft).
const BELOW = '<path d="M8 13.5V5M4.5 8.5L8 5l3.5 3.5"/><path d="M3 2.5h10" opacity=".5"/>';
// The video line's film strip (#254 draft).
const FILM = '<rect x="2" y="3" width="12" height="10" rx="2"/><path d="M5 3v10M11 3v10M2 6.5h3M2 9.5h3M11 6.5h3M11 9.5h3"/>';
function glyph(markup: string, viewBox: string, width: string): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({ viewBox, fill: "none", stroke: "currentColor", "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" })) el.setAttribute(k, v);
  el.innerHTML = markup; // fixed markup from this file
  return el;
}

export interface ExtrasOn {
  add: (files: File[]) => void;
  remove: (key: string) => void;
  /** The browser could not draw this extra's picture: remember it, so it is never tried again. */
  unreadable: (key: string) => void;
}

/** What an extra tile says: the status beside its name, and the angle chip on its picture once QC measured it. */
export function extraLook(x: Pick<Extra, "state" | "progress" | "yaw_deg" | "pitch_deg" | "code" | "measured">) {
  const st = extraStatus(x);
  const angle = st.tone === "ok" ? st.text || null : null; // no QC entry yet (#301): calm, no status and no chip
  return { tone: st.tone, status: st.tone === "ok" ? (angle ? t.ok : "") : st.text, chip: angle, unused: st.unused };
}

/** The phone order (style.css `.slots > .slot { order: var(--o) }`): the slots and their pickers take 0 to 2·6 − 1,
 *  so the extras follow the video in their own order and the add tile comes last (#825). */
export const extraOrder = (i: number) => 2 * SLOTS.length + i;

/** The extra's picture: the photo, the front silhouette while a HEIC decodes (breathing) or after it failed (still). */
function picture(p: ReturnType<typeof pictureState>, broken: () => void): Node {
  if (p.kind === "img") return h("img", { class: "face loading", src: p.url, alt: "", onload: (e) => (e.target as HTMLElement).classList.remove("loading"),
    onerror: (e) => { (e.target as HTMLElement).replaceWith(poseSilhouette(0, true)); broken(); } }); // never the broken icon (#361 review)
  if (p.kind !== "none") return poseSilhouette(0, p.kind === "failed");
  return h("span", { class: "pict" }, glyph(PICT, "0 0 22 22", "1.6"));
}

function tile(x: Extra, i: number, preview: string | undefined, heic: "decoding" | "failed" | undefined, on: ExtrasOn): HTMLElement {
  const look = extraLook(x), name = `${t.extras.asExtra} ${i + 1}`;
  const icon = look.tone === "busy" ? statusIcon(busyIcon(x.state === "uploading" ? t.uploading : "")) : statusIcon(look.tone);
  return h("article", { class: `slot compact filled extra${look.tone === "notOk" ? " error" : ""}`, style: `--o:${extraOrder(i)}` },
    h("div", { class: "pose" }, picture(pictureState(preview, heic), () => on.unreadable(x.key)),
      look.chip ? h("span", { class: "chip ang" }, look.chip) : null),
    h("div", { class: "meta" },
      h("div", { class: "name" }, h("h3", { class: "h3" }, name),
        look.status ? h("span", { class: `status${look.tone === "notOk" ? " failed" : ""}`, role: "status" }, icon, look.status) : null), // no QC entry yet: no status
      x.state === "uploading" ? h("div", { class: "meter" }, h("i", { style: `width:${Math.round((x.progress ?? 0) * 100)}%` })) : null,
      look.unused ? h("p", { class: "msg" }, t.extras.unused) : null,
      h("div", { class: "actions" }, h("span", { class: "grow" }),
        h("button", { class: "link", "aria-label": t.extras.removeOne(name), "data-key": `extra:${x.key}`, onclick: () => on.remove(x.key) }, t.remove))));
}

/** The last tile: a drop zone with the choose button (many files at once) and, where it fits, the take button. */
function addTile(accept: string, on: ExtrasOn, choose: (open: () => void) => HTMLElement, take: HTMLElement | null, n: number): HTMLElement {
  const input = h("input", { type: "file", multiple: true, hidden: true, accept,
    onchange: (e: Event) => { const el = e.target as HTMLInputElement, f = [...(el.files ?? [])]; el.value = ""; if (f.length) on.add(f); } }) as HTMLInputElement;
  const el = h("article", { class: "slot compact add", style: `--o:${extraOrder(n)}`,
    ondragover: (e: Event) => { e.preventDefault(); el.classList.add("over"); },
    ondragleave: () => el.classList.remove("over"),
    ondrop: (e: Event) => {
      e.preventDefault(); e.stopPropagation(); el.classList.remove("over");
      const f = [...((e as DragEvent).dataTransfer?.files ?? [])]; if (f.length) on.add(f);
    } },
  // The + area is a button too, the same choose as Fotoğraf seç (design #355).
  h("button", { type: "button", class: "pose", "aria-label": `${t.extras.add}, ${t.pick}`, "data-key": "extra:add", onclick: () => input.click() },
    h("span", { class: "plus" }, glyph(PLUS, "0 0 16 16", "2"))),
  h("div", { class: "meta" }, h("div", { class: "name" }, h("h3", { class: "h3" }, t.extras.add)),
    h("p", { class: "small muted" }, t.extras.addHint),
    h("div", { class: "actions" }, h("span", { class: "pair" }, choose(() => input.click()), take), input)));
  return el;
}

/** The extra tiles and the add tile, to follow the optional slots in the same grid. */
export function extraTiles(list: readonly Extra[], previews: ReadonlyMap<string, string>, heic: ReadonlyMap<string, "decoding" | "failed">, accept: string, on: ExtrasOn,
  choose: (open: () => void) => HTMLElement, take: HTMLElement | null): HTMLElement[] {
  return [...list.map((x, i) => tile(x, i, previews.get(x.key), heic.get(x.key), on)), addTile(accept, on, choose, take, list.length)];
}

/** The lines above the grid: the kicker with the count of extras, then the lead. */
export function optionalHead(count: number): HTMLElement[] {
  return [h("div", { class: "g-head" }, h("p", { class: "kicker" }, t.optional), h("span", { class: "small muted" }, count ? t.extras.count(count) : "")),
    h("p", { class: "small muted x-lead" }, t.optionalLead)];
}
/** The lines under the grid: the photo-from-below hint and the video line. */
export function optionalFoot(): HTMLElement[] {
  return [h("p", { class: "small muted x-hint" }, glyph(BELOW, "0 0 16 16", "1.6"), h("span", {}, t.extras.belowHint)),
    h("p", { class: "small muted x-video" }, glyph(FILM, "0 0 16 16", "1.6"), h("span", {}, t.extras.video))];
}
