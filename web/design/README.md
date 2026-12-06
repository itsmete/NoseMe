# Web design hand-off

Design for the NoseMe web app: tokens, components, strings and static draft screens. TM wires the logic;
nothing here calls the API. Design lead: MC.

## Files

| Path | What | TM uses it as |
|---|---|---|
| `tokens.css` | Colors, type, radii, space, motion (Grafit v2, Figma node `11:26`) | Import first. Use the variables, never raw values. |
| `components.css` | Top bar, steps, buttons (and `.btn-cta`, the one start call on the home page), tabs, toggle, choice, status shapes, sheet | Import second. Class names are the spec. |
| `strings.tr.json` | All UI text in Turkish (decision 10) | The one strings file. API and ML messages come ready from the server. |
| `compare-measures.md` | Measures, bands, lines and states for the compare screen (#110, F15) | The spec for `measure.ts` and the analysis panel |
| `drafts/index.html` | Links to every screen and state | Start here. |
| `drafts/tm-requests.html` | Design for TM's open issues (#102, #115, #110, #112, #19) | Spec and live states per issue; start here for those cards |
| `drafts/home.html` | Landing page | Hero with the live head, how it works, privacy |
| `drafts/capture.html` | Phone camera guide (F1 on phone) | Dark screen, pose outline, checks, shutter, review |
| `drafts/upload.html` | Photo upload (F1, F2) | Layout, slot states, action bar |
| `drafts/processing.html` | Progress: the forming head, no clock (DECISIONS row 18) | Running, queued, failed and done states |
| `drafts/tool-panel.html` | Editor (F5 to F7, F10, F11) | Tool rows, hover region and arrows, camera |
| `drafts/compare.html` | Compare (F8, F9, F15 to F17), aesthetics panel, export sheet | Side by side, curtain, overlays, panel |
| `drafts/sheet.html` | Pafta, A4 landscape (F17) | 6 views × before/after, changes, measures, print CSS |
| `drafts/states.html` | Empty and error states, delete confirm | One shape, title, text, one action per state |
| `drafts/head3d.js` | Shared 3D head for the drafts | Look (lights, tone mapping), overlay math, `renderYaws` stills of the demo head for 2D drafts (upload, camera, video frames). Placeholder mesh and tool moves. |
| `drafts/make_flame_head.py` | Builds the placeholder head into `outputs/design/` | Drafts only |

## Run the drafts

```bash
(cd web && npm ci)                                          # three 0.187.0 and the font, pinned and hash-checked
.venv/bin/python web/design/drafts/make_flame_head.py      # needs assets/flame; writes outputs/design/ (gitignored)
python3 -m http.server 8773 --bind 127.0.0.1               # from the repo root
```

Open `http://localhost:8773/web/design/drafts/`. Three.js 0.187.0 and the Schibsted Grotesk font load from
`web/node_modules`, from our own server: no draft loads anything from a third party, because the upload and camera
screens can hold a face (RULES.md 5).

## Rules for the screens

- Language: sentence case, buttons start with a verb, no exclamation marks, emoji or em dashes, numbers with units.
- Depth from tone, no box inside a box. One dark button per screen. Status is a shape (check, half disc, ring,
  triangle, diamond); the word sits next to it.
- Accent `--accent` only for the focus ring, the highlighted nose region and the top diff-map band.
- Hover: a darker tone rises from the bottom edge; press sinks 1 px. **MC decision: no hard-shadow hover**
  (Grafit has one; this project does not use it).
- Before and after are always labeled. Targets are at least 44 px (a doctor and a patient look together).
- Works from 375 px up. On phones the head stays on top and the panel scrolls below.

## Behaviors to wire

| Where | Behavior |
|---|---|
| Upload | Slot states: empty, drag over, uploading (%), checking, ok, usable with warning, not ok (QC error text in `--accent-dark` with a diamond), too large (offer to shrink, decision 13). Limits from `GET /api/v1/limits`. The button stays disabled until `capture.ready`. Three equal tiles always (`minmax(0, 1fr)`): a filled tile is as wide as an empty one, so Kaldır never makes a column jump; under a 266 px tile content the choose and take buttons drop their icons, never their words. A tile whose picture or state changed eases in (picture fades 320 ms, text rises 4 px in 260 ms); the others stay still. "İsteğe bağlı" is one grid of the same tiles (MC, 6 Dec): the right and left profile as ready poses (a "Hazır poz" chip while empty), the video, then each extra photo (`POST .../extras`, its measured angle as a chip, Kaldır), and last a "Fotoğraf ekle" tile with the same two buttons as an empty slot: Fotoğraf seç (several files at once) and Fotoğraf çek; its + area is a button for Fotoğraf seç too, and each chosen file becomes a tile of its own. Until the demo head's pictures are ready, each tile shows that head's own outline at the nearest angle (traced from the same 360 × 440 renders, so the picture lands on it), colourless and breathing (MC, 6 Dec). The video tile's turn arrow is one solid band on the near half of the orbit, with a lighter top face for its thickness toward the viewer; no far, dotted half. Fotoğraf seç carries a half-open folder icon. Several photos at once (MC, 6 Dec): the placement sheet shows cards in three columns (two on a phone): the photo, square, on top, its place and angle in bold, the file name shortened with "…", and the place menu below; the ones not placed follow under "Yerleştirilemedi" with their reason in full. The cards scroll inside the sheet and the foot stays. |
| Processing | Poll the job every `poll_ms`. No clock on any screen (DECISIONS row 18, MC 5 Dec): the forming head, `progress` as a thin bar (never goes back) and one line of state. Failed: the title "Model hazırlanamadı", no "Bu sayfayı kapatmayın" line, the error text and "Fotoğraflara dön" / "Tekrar dene". Done: open the editor; until its first frame the editor shows "Model açılıyor", with no time and no done sentence. |
| Editor | One open tool row at a time. Opening a tool flies the camera to its `reference_view` (520 ms, ease-out). Hover on a row: tint the tool's vertices by weight and draw the region outline (weight 0.2 contour) and the two direction arrows; hover on an end button: that arrow stays ink, the other fades. Slider fill starts at 0. End verbs: `tools.<id>.min` and `.max` in the strings file. Undo stack, Ctrl+Z. "Orijinal" (top right of the view, or the O key): while held, the nose eases to the original in 140 ms (all tool values scaled to 0) and the hatching and arrows hide; release brings the edit back, nothing is lost. Disabled with no change; a tap under 250 ms shows `editor.peekHint` for 1.8 s. "İyileştir" (the four-point AI sparkle, a dark pill beside the title; MC, 6 Dec) opens a menu of bands (Kadın, Erkek, Genel; `analysis.bands`). The pick runs `idealValues` (head3d.js): the tool values nearest to the current ones that bring the panel's measures into that band, plus a straight dorsal line (women −1.5 to 0 mm, men −0.5 to 1 mm above the nasion–tip line). The tools glide there in 650 ms as one undo step. No line under the title afterwards (MC, 6 Dec: the moving tools say it). Approved additions (MC, 6 Dec): an **ideal band** on the open slider, solid `--lav`, where the most measures are in band with the other tools as they are (only the open row; computed once changes stop); **Hazır stiller** under the title (Düz sırt, Kalkık uç, İnce uç, Küçük burun): a press darkens the chip at once and glides those tools in 380 ms, a second press glides them back, one undo step each; **Ölçümler** rows at the end of the tool list (the panel measures plus the dorsal line): a click turns the camera to the measure (profile, or front for the alar ratio) and draws its lines and value on the head; **clickable arrows**: the arrows on the nose are 4 px with a 26 px hit area, a press steps the open tool, a hold keeps stepping (one undo step); **Orijinal görüntü** (renamed from Orijinal) with an **Orijinal çizgi** switch beside it, off by default, that draws the original nose as a dashed profile line from the side. Dropped after trying: live measure chips over the head, a drag handle on the nose. |
| Views | Hover on a view button previews that camera; leaving the group flies back; click keeps it. Manual orbit clears the selection. |
| Compare | One camera for both heads. Side by side (stacks on tall screens) or curtain (starts at the nose, drag or arrow keys). Toggles: measurement lines, diff map (stepped and signed, DECISIONS row 21: bands 0.1 / 0.5 / 1 / 1.5 / 2 mm by size, inward on the cool scale and outward on the warm one, the sign from the original surface normal; the colour goes on after the light so it matches the legend; max change outside the nose as a caption), profile balance (E-line, zero meridian through the nasion, chin distance). |
| Aesthetics | `docs/AESTHETICS.md` section 3. Eight measures, before → after, ideal band per band set (Genel, Kadın, Erkek; never inferred from the face), a check when inside. "{n} of 8 in range", no single score. Calm notes when a value leaves a wide band. |
| Home | The hero head turns slowly and eases between before and after; 30 fps cap, still with reduced motion. Use the demo head, never a user's. |
| Home head | Studio look from `head3d.js` (`makeHeroMesh`, `setupStudio`): fixed lights and the head turning on a pivot, baked occlusion, skin detail and T-zone shine in the shader, short hair, a scan-in from the top on first load, then shadows. The pointer leans the head a little. In the product this is a prepared demo head, never a user's. |
| Mouth | The template mouth is an open slit. Draw the skin double-sided with a dark inside, or the page shows through as a pale line between the lips. |
| Capture | Checks come from an on-device detector on preview frames (light, centered, one face, and the yaw as MediaPipe reads it: about 39° for a real 45°, within 5°; the label keeps "hedef 45°"). The shutter fills white when all pass but always works. Review: Yeniden çek / Kullan; after the third shot open upload with the slots filled. Galeriden seç opens the file picker for the same slot. One capture guide on every device (TM #732): the 3-shot start on a phone (on a desktop Başla stays on upload, where photos from a phone are dropped), and a slot's or the extras tile's Çek on upload for that one slot (`capture.html?slot=right90`; `…=extra` takes any angle); From upload the guide is drawn over the page, no page change (MC, 6 Dec): it fades in, Kullan fills the slot and fades it out, Vazgeç or Esc only fades it out, Galeriden seç opens upload's file picker for the slot. Desktop: the same dark screen, the view centred, Esc is Vazgeç. The finder is Face ID style: an oval cut-out (4:5, about 62 % of the width) with the outside dimmed to ink 55 %, a ring of 60 ticks; the ticks on the side to turn toward light up and breathe, narrowing as the angle closes in (the preview is a mirror); all checks passed, every tick goes white and a sweep fills them clockwise during the 1.5 s hold, then the shutter fires. No face lines. A profile slot: the angle row says "Tam profil" (neutral), one-face is hidden, `assist.guide.profile` below, the shutter always works and there is no hold. After Verilerimi sil the app shows the deleted state, then home (MC's call, TM #723). |
| Pafta | Render the 12 views offscreen once (same camera per view for both heads), then print. `@page A4 landscape`, margin 0. PNG export = the same page rasterized. The band set is the one chosen on compare. |
| Dark mode | One dark theme for every screen, following the system setting (MC, 6 Dec: "consistent bir dark mode"). `tokens.css` redefines every colour under `prefers-color-scheme: dark`, so pages need no rules of their own: surfaces go near-black in steps (`--bg` #121213, `--panel` #1C1C1E, `--row` #2A2A2D), text goes light (`--ink` #F2F2F0, `--body` #D4D4D1), and the one dark button turns bright (`--deep` #ECECEA with dark text). Menus use the `--pop` tokens (a dark grey a step above the panel), sheets a darker scrim, and the 3D stages' glow uses the `--stage-*` tokens. `data-theme="light"` pins a page light: the Pafta (paper) and the camera screen (dark either way). `data-theme="dark"` forces dark. A theme switch sits at the right end of the top bar (MC, 6 Dec): an icon button, the moon in light and the sun in dark (`app.theme` labels). Until it is pressed the page follows the system; a press pins light or dark and is remembered on that device. Pinned pages (the Pafta, the camera screen) show no switch. In the drafts `?theme=dark`, `?theme=light` or `?theme=auto` does the same (`drafts/theme.js`). The app mirrors `tokens.css` into `web/src/tokens.css` and keeps the same rule: no raw colours outside the tokens. |
| States | `notFound` (404 on a capture or job), `queueFull` (retries by itself; a pulse and "Yer bekleniyor", no countdown, DECISIONS rows 18 and 22), `offline` (keeps the user's place), `loadFailed` (head.glb missing or broken), `deleted`. "Verilerimi sil" always opens the same confirm sheet in place, on the screen where it was pressed (`drafts/sheets.js`), then `DELETE /api/v1/captures/{id}`. Every sheet closes with motion too: it sinks 10 px and fades in 180 ms. Links fade their colour and underline; tabs, rows and choices ease their tone. |
| Export | Sheet: GLB or OBJ, what the zip holds, the changes list, then the sheet (PNG or PDF). `POST /api/v1/jobs/{id}/export`. |

## Placeholders and limits

- The draft head is the FLAME template, subdivided to 80k vertices, with the FLAME texture-space mean baked in.
  **The product loads the job's `head.glb` and `tools.json` as they are and never subdivides** (tool indices
  point at `head.glb` vertices, `docs/ML_INTERFACE.md` section 1). Region outlines and arrows then come from the
  real tool weights and vectors.
- Draft tool moves, landmark picks and measures are stand-ins for `noseme_ml.tools.apply_tools` and
  `landmarks.json`.
- FLAME texture space: CC BY-NC-SA 4.0, non-commercial. It stays in `assets/` and `outputs/` (gitignored).
- No real face anywhere in this folder or its screenshots.
