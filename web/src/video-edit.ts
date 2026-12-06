// The video editor (web/design/drafts/upload.html openVideoEditor, MC 6 Dec): a sheet over the upload screen with the
// video, a strip of its own frames to cut the part to keep ("Bu bölümü yükle"), and one card per pose with the frame
// we picked for it. Picks come from the tile's own frame search (readFrames, nearestFrame); "Bu anı koy" puts the moment
// under the play head in a pose's place. Everything is read in this tab; only what the person adds is uploaded.
import "./dialog-scrim.css"; // its own file: also on the drafted screens, where style.css is off
import type { Analysis } from "./analysis/analyze";
import { readFrames, videoFrames } from "./analysis/assist";
import type { PhotoSlot } from "./analysis/pose";
import { closeMs, onScrim } from "./confirm";
import { h } from "./dom";
import { slotText, t } from "./strings";
import { poseSilhouette, STEPS } from "./upload-view";
import { autoPicks, cardNote, drag, firstPart, type Grip, limitLine, missingLine, mmss, rangeParts, searchTimes, spentSlots, stripTimes, ticked, trimShown, useLabel } from "./video-edit-view";
import { freeze, jpeg } from "./webcam";

type Analyze = (image: Blob) => Promise<Analysis | null>;
/** A pose's frame: found by the search or put by hand, ticked to be added. */
interface Pick { time: number; yaw: number | null; hand: boolean; image: Blob; url: string; on: boolean }

export interface EditOn {
  analyze: Analyze;
  maxSeconds: number;
  /** The browser can record a part of the video (media.ts canClip). */
  canClip: boolean;
  /** The slot has a photo already, or one on its way: its pick does not come ticked. */
  filled(slot: PhotoSlot): boolean;
  /** "Seçilenleri ekle": the ticked frames, each as its slot's photo. */
  use(picks: { slot: PhotoSlot; file: File }[]): void;
  /** "Bu anı ek fotoğraf yap". */
  extra(file: File): void;
  /** "Bu bölümü yükle": the part from `a` to `b` seconds. */
  trim(a: number, b: number): void;
  /** A search of the whole video found nothing for these poses. */
  spent(slots: PhotoSlot[]): void;
  /** The sheet has gone, by any way out. */
  closed(): void;
}

// The pose drawn on a card with no frame (upload.ts YAW: positive shows the right cheek).
const POSE_YAW: Record<PhotoSlot, number> = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90 };
const PLAY = '<path d="M3.5 2.2v9.6L11.5 7z"/>';
const PAUSE = '<rect x="3" y="2.5" width="3" height="9" rx="1"/><rect x="8" y="2.5" width="3" height="9" rx="1"/>';
function icon(markup: string): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("viewBox", "0 0 14 14");
  el.setAttribute("fill", "currentColor");
  el.setAttribute("aria-hidden", "true");
  el.innerHTML = markup; // fixed markup from this file
  return el;
}
const yawOf = (a: Analysis | null) => (a && "angles" in a ? a.angles.yaw : null);

/** Opens the editor for `file`. Esc, the scrim and Kapat close it; focus goes back where it was. */
export function videoEditor(file: File, on: EditOn): { close(): void } {
  const opener = document.activeElement as HTMLElement | null;
  const url = URL.createObjectURL(file), urls: string[] = [];
  let dur = 0, a = 0, b = 0, now = 0, playing = 0, gone = false, note = "";
  let picks: Partial<Record<PhotoSlot, Pick>> = {};
  let search: { n: number; total: number; done: boolean } | null = null;

  const vid = h("video", { playsinline: true, muted: true, preload: "auto", "aria-label": slotText.video.label }) as HTMLVideoElement;
  const time = h("span", { class: "chip ve-t" }), pop = h("span", { class: "ve-pp", "aria-hidden": "true" });
  const view = h("div", { class: "ve-view", onclick: () => { const was = !!playing; toggle(); pop.replaceChildren(icon(was ? PAUSE : PLAY)); pop.classList.remove("go"); void pop.offsetWidth; pop.classList.add("go"); } },
    vid, time, pop);
  const thumbs = h("div", { class: "ve-thumbs" });
  const sel = h("div", { class: "ve-sel" }, h("i", { class: "h l", "data-h": "a" }), h("i", { class: "h r", "data-h": "b" }));
  const strip = h("div", { class: "ve-strip" }, thumbs, sel);
  const play = h("button", { type: "button", class: "btn btn-small ve-play", onclick: () => toggle() });
  const range = h("span", { class: "ve-range" }), limit = h("span", { class: "tiny ve-limit" });
  const trim = h("button", { type: "button", class: "btn btn-small btn-primary", hidden: true, onclick: () => { close(); on.trim(a, b); } }, t.videoEdit.trimDo);
  const pane = h("div", { class: "ve-pane" });
  const dialog = h("dialog", { class: "scrim pick video-edit", "aria-labelledby": "ve-title" }, h("div", { class: "sheet" },
    h("div", { class: "head" }, h("h2", { class: "h2", id: "ve-title" }, t.videoEdit.title), h("p", { class: "small muted" }, t.videoEdit.lead)),
    view, h("div", { class: "ve-time" }, strip, h("div", { class: "ve-meta" }, play, range, trim, limit)), pane,
    h("div", { class: "foot" }, h("button", { type: "button", class: "btn", onclick: () => close() }, t.videoEdit.close)))) as HTMLDialogElement;

  function stop() {
    clearInterval(playing);
    playing = 0;
    vid.pause();
    draw();
  }
  function seek(x: number) {
    now = Math.max(0, Math.min(dur, x));
    vid.currentTime = now;
    draw();
  }
  function toggle() {
    if (!dur) return;
    if (playing) return stop();
    if (now < a || now >= b - 0.05) seek(a); // play the kept part
    void vid.play().catch(() => {});
    playing = window.setInterval(() => {
      now = vid.currentTime;
      if (now >= b) { now = b; stop(); }
      draw();
    }, 50);
    draw();
  }
  function draw() {
    if (!dur) return;
    Object.assign(sel.style, { left: `${(a / dur) * 100}%`, width: `${((b - a) / dur) * 100}%` });
    const lim = limitLine(a, b, on.maxSeconds);
    sel.classList.toggle("over", lim.over);
    range.textContent = t.videoEdit.range(...rangeParts(a, b));
    limit.textContent = lim.text;
    limit.classList.toggle("over", lim.over);
    limit.classList.toggle("muted", !lim.over);
    time.textContent = mmss(now);
    play.replaceChildren(icon(playing ? PAUSE : PLAY), playing ? t.videoEdit.pause : t.videoEdit.play);
    trim.hidden = !trimShown(a, b, dur, on.canClip);
    (trim as HTMLButtonElement).disabled = lim.over;
  }

  // A press on an end moves that end, on the part moves it whole, elsewhere moves the play head; the drag follows.
  strip.addEventListener("pointerdown", (e) => {
    if (!dur) return;
    const r = strip.getBoundingClientRect(), at = (x: number) => ((x - r.left) / r.width) * dur;
    const target = e.target as HTMLElement, h0 = target.dataset.h;
    const grip: Grip = h0 === "a" || h0 === "b" ? h0 : target.closest(".ve-sel") ? "part" : "seek";
    const from = { a, b, t0: at(e.clientX) };
    stop();
    strip.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const next = drag(grip, at(ev.clientX), from, dur, on.maxSeconds);
      a = next.a;
      b = next.b;
      seek(next.now);
    };
    move(e);
    strip.addEventListener("pointermove", move);
    strip.addEventListener("pointerup", () => strip.removeEventListener("pointermove", move), { once: true });
  });

  const keep = (image: Blob) => { const u = URL.createObjectURL(image); urls.push(u); return u; };
  // The moment under the play head, at the video's full size.
  const moment = () => (vid.readyState >= 2 ? jpeg(freeze(vid)) : Promise.resolve(null));

  // The tile's own search over the kept part; each pose gets the frame it would take, when close enough.
  async function find() {
    if (search && !search.done) return;
    stop();
    const from = a, to = b, times = searchTimes(from, to);
    const mine: NonNullable<typeof search> = { n: 0, total: times.length, done: false }; // "0 / 24" while the frames are taken
    search = mine;
    picks = {};
    note = "";
    drawPane();
    let read: Awaited<ReturnType<typeof readFrames>> = null;
    try {
      read = await readFrames(file, times, on.analyze, (n, total) => {
        if (gone || search !== mine) return false;
        Object.assign(mine, { n, total });
        drawPane();
        return true;
      });
    } catch {
      note = t.videoUnreadable;
    }
    if (gone || search !== mine) return;
    if (read) {
      const found = autoPicks(read.map((f) => f.analysis));
      for (const slot of STEPS) {
        const i = found[slot];
        if (i === undefined) continue;
        const f = read[i]!;
        picks[slot] = { time: f.time, yaw: yawOf(f.analysis), hand: false, image: f.image, url: keep(f.image), on: ticked(on.filled(slot)) };
      }
      on.spent(spentSlots(found, from, to, dur));
    }
    mine.done = true;
    drawPane();
  }

  async function putNow(slot: PhotoSlot) {
    stop();
    const image = await moment();
    if (!image || gone) return;
    const a0 = await on.analyze(image);
    if (gone) return;
    picks[slot] = { time: now, yaw: yawOf(a0), hand: true, image, url: keep(image), on: ticked(on.filled(slot), true) };
    note = "";
    drawPane();
  }
  async function extraNow() {
    stop();
    const image = await moment();
    if (!image || gone) return;
    on.extra(new File([image], "extra-video.jpg", { type: "image/jpeg" }));
    note = t.videoEdit.added(t.videoEdit.extra);
    drawPane();
  }
  const ticks = () => STEPS.filter((s) => picks[s]?.on);
  function useTicked() {
    const list = ticks().map((slot) => ({ slot, file: new File([picks[slot]!.image], `${slot}-video.jpg`, { type: "image/jpeg" }) }));
    close();
    on.use(list);
  }

  function card(slot: PhotoSlot, wait: boolean) {
    const p = picks[slot], name = slotText[slot].label;
    const box = p ? h("input", { type: "checkbox", checked: p.on, "aria-label": name, onchange: (e) => {
      p.on = (e.target as HTMLInputElement).checked;
      if (p.on) seek(p.time); // a tick follows its frame: the video goes to that moment
      const use = pane.querySelector<HTMLButtonElement>("[data-ve=use]");
      if (use) { use.textContent = useLabel(ticks().length); use.disabled = !ticks().length; }
    } }) : null;
    return h("div", { class: `ve-card${p || wait ? "" : " none"}${wait ? " wait" : ""}` },
      h("label", { class: "th", style: p ? `background-image:url(${p.url})` : "" }, p ? null : poseSilhouette(POSE_YAW[slot], true), box),
      h("span", { class: "nm" }, name), h("span", { class: "an" }, wait ? "" : cardNote(slot, p ?? null, on.filled(slot))),
      wait ? null : h("button", { type: "button", class: "link ve-now", onclick: () => void putNow(slot) }, t.videoEdit.putNow));
  }
  function drawPane() {
    if (gone) return;
    if (!search) return pane.replaceChildren(...(note ? [h("p", { class: "ve-note" }, note)] : []));
    const done = search.done, share = search.total ? (search.n / search.total) * 100 : 0;
    const miss = done ? missingLine((s) => !!picks[s], on.filled) : "";
    pane.replaceChildren(...[
      h("p", { class: "small muted ve-read" }, done ? t.videoEdit.framesHint : t.videoEdit.autoReading(search.n, search.total)),
      done ? null : h("div", { class: "bar" }, h("i", { style: `width:${share}%` })),
      h("div", { class: "ve-res" }, ...STEPS.map((s) => card(s, !done))),
      miss ? h("p", { class: "ve-note" }, miss) : null,
      done ? h("div", { class: "row" },
        h("button", { type: "button", class: "btn btn-primary", "data-ve": "use", disabled: !ticks().length, onclick: useTicked }, useLabel(ticks().length)),
        h("button", { type: "button", class: "btn", onclick: () => void extraNow() }, t.videoEdit.extraNow),
        h("button", { type: "button", class: "link", onclick: () => void find() }, t.videoEdit.rerun)) : null,
      note ? h("p", { class: "ve-note" }, note) : null].filter((el): el is HTMLElement => !!el));
  }

  function close() {
    if (gone) return;
    gone = true;
    stop();
    dialog.classList.add("out"); // sinks and fades, then goes
    setTimeout(() => {
      dialog.close();
      dialog.remove();
      vid.removeAttribute("src");
      for (const u of [url, ...urls]) URL.revokeObjectURL(u);
      opener?.focus();
      on.closed();
    }, closeMs(matchMedia("(prefers-reduced-motion: reduce)").matches));
  }

  dialog.addEventListener("click", (e) => { if (onScrim(e.target, dialog)) close(); });
  dialog.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  document.body.append(dialog);
  dialog.showModal();
  play.focus();
  vid.onloadedmetadata = () => {
    if (gone) return;
    dur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 0;
    if (!dur) { note = t.videoUnreadable; return drawPane(); }
    ({ a, b } = firstPart(dur, on.maxSeconds));
    const cells = stripTimes(dur).map(() => h("span"));
    thumbs.replaceChildren(...cells);
    // The strip shows the video's own frames; a codec the browser cannot seek leaves it plain.
    videoFrames(file, stripTimes(dur)).then((frames) => {
      if (gone) return;
      frames.forEach((f, i) => { if (cells[i]) cells[i].style.backgroundImage = `url(${keep(f.image)})`; });
    }, () => {});
    seek(0);
    void find();
  };
  vid.onerror = () => { if (!gone) { note = t.videoUnreadable; drawPane(); } };
  vid.src = url;
  return { close };
}
