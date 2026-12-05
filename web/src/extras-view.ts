// The "Ek fotoğraflar" area of the upload screen (web/design/drafts/upload.html, #254; DECISIONS row 25). Each tile
// shows the angle QC measured, or why it could not; nothing here asks for an angle. The video line waits for #249 C.
import { h } from "./dom";
import { type Extra, extraStatus } from "./extras";
import { t } from "./strings";
import { busyIcon, statusIcon } from "./upload-view";

const ICON = { ok: "ok", usable: "usable", notOk: "notOk" } as const;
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
}

function tile(x: Extra, i: number, preview: string | undefined, on: ExtrasOn): HTMLElement {
  const st = extraStatus(x);
  const icon = st.tone === "busy" ? statusIcon(busyIcon(x.state === "uploading" ? t.uploading : "")) : statusIcon(ICON[st.tone]);
  return h("div", { class: st.tone === "notOk" ? "xt bad" : "xt" },
    h("div", { class: "pic" }, preview ? h("img", { src: preview, alt: "" }) : glyph(PICT, "0 0 22 22", "1.6")),
    h("button", { class: "x", "aria-label": t.extras.removeOne(`${t.extras.asExtra} ${i + 1}`), onclick: () => on.remove(x.key) }, statusIcon("notOk")),
    x.state === "uploading" ? h("div", { class: "bar" }, h("i", { style: `width:${Math.round((x.progress ?? 0) * 100)}%` })) : null,
    st.text ? h("span", { class: "st", role: "status" }, icon, st.text) : null, // no QC entry yet: no chip
    st.unused ? h("p", { class: "why" }, t.extras.unused) : null);
}

/** The whole area: title and count, the lead, a tile per extra, and the add box (click or drop, many at once). */
export function extrasSection(list: readonly Extra[], previews: ReadonlyMap<string, string>, accept: string, on: ExtrasOn): HTMLElement {
  const input = h("input", { type: "file", multiple: true, hidden: true, accept,
    onchange: (e: Event) => { const f = [...((e.target as HTMLInputElement).files ?? [])]; if (f.length) on.add(f); } }) as HTMLInputElement;
  const drop = h("div", { class: "xadd",
    ondragover: (e: Event) => { e.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (e: Event) => {
      e.preventDefault(); e.stopPropagation(); drop.classList.remove("over");
      const f = [...((e as DragEvent).dataTransfer?.files ?? [])]; if (f.length) on.add(f);
    } },
  h("button", { class: "add", onclick: () => input.click() }, h("i", {}, glyph(PLUS, "0 0 16 16", "2")), t.extras.add), input);
  return h("section", { class: "group extras" },
    h("div", { class: "g-head" }, h("p", { class: "kicker" }, t.extras.title),
      h("span", { class: "small muted" }, list.length ? t.extras.count(list.length) : "")),
    h("p", { class: "small muted x-lead" }, t.extras.lead),
    h("p", { class: "small muted x-hint" }, glyph(BELOW, "0 0 16 16", "1.6"), h("span", {}, t.extras.belowHint)),
    h("div", { class: "xs" }, ...list.map((x, i) => tile(x, i, previews.get(x.key), on)), drop),
    h("p", { class: "small muted x-video" }, glyph(FILM, "0 0 16 16", "1.6"), h("span", {}, t.extras.video)));
}
