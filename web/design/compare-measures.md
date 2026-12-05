# Compare: measurement lines and analysis panel (#110, F15)

Hand-off for TM's #110. Draft: `drafts/compare.html`. Formulas: `docs/ML_INTERFACE.md` section 6 (contract,
wins on conflict). Measures, bands and notes: `docs/AESTHETICS.md` sections 3, 4 (B, C, D) and 7.
All angles in the YZ plane. Read moved points by `index` after tools.

## What is measured

**Raw values** (section 6, no ideal band). Panel section "Ölçüler", before → after, mm with one decimal.

| id | Turkish | Formula | Read in |
|---|---|---|---|
| `tipProjection` | Burun ucu çıkıklığı | Z(`pronasale`) − Z(alar crease midpoint) | profile |
| `noseLength` | Burun uzunluğu | \|`nasion` − `pronasale`\| | profile |
| `alarBase` | Kanat tabanı genişliği | \|`alar_crease_left` − `alar_crease_right`\| | front |

**Aesthetic measures** (AESTHETICS section 3, the "yes" rows). One row each, with an ideal band.

| id | Turkish | Formula | Genel | Kadın | Erkek | Wide band, note |
|---|---|---|---|---|---|---|
| `nasofrontal` | Alın-burun açısı | at `nasion`, `glabella`–`pronasale` | 115–130° | 115–130° | 115–130° | < 105°: `lowRadix` |
| `nasolabial` | Burun-dudak açısı | at `subnasale`, `columella`–`labrale_superius` | 90–105° | 100–105° | 90–95° | > 120°: `overRotated` |
| `nasofacial` | Burun-yüz açısı | line `glabella`–`pogonion` vs `nasion`–`pronasale` | 30–40° | same | same | |
| `nasomental` | Burun-çene açısı | at `pronasale`, `nasion`–`pogonion` | 120–132° | same | same | |
| `goode` | Goode oranı | `tipProjection` / `noseLength` | 0,55–0,60 | same | same | > 0,67: `overProjected` |
| `eline` | E çizgisi, üst dudak | signed distance `labrale_superius` to line `pronasale`–`pogonion`, behind = − | −6 ile −2 mm | same | same | |
| `chin` | Çene, sıfır meridyeni | Z(`pogonion`) − Z(`nasion`) | −4 ile 2 mm | −4 ile 0 mm | −2 ile 2 mm | |
| `alarIntercanthal` | Kanat genişliği / göz arası | \|`alar_left`–`alar_right`\| / \|`endocanthion_left`–`endocanthion_right`\| | 0,90–1,10 | same | same | |

- Strings: `analysis.measures.*`, `analysis.raw.*`, `analysis.notes.*`, `analysis.bands.*` in `strings.tr.json`.
- Band set is the user's pick (Genel default). **Never infer sex from the face.**
- Simons ratio is left out: its ideal is unverified (AESTHETICS [15]). Columella show needs a contract point.
- The draft's landmark picks are stand-ins; the app reads `landmarks.json`.

## Layout

Panel on the right of compare (on phones below the heads):
1. Title "Estetik analiz", then the summary: big `n / 8` (after) and "8 ölçümden n tanesi ideal aralıkta.
   Öncesi: m." **No single harmony score.**
2. Band tabs Genel / Kadın / Erkek, then the hint line `analysis.hint`.
3. One row per aesthetic measure: check shape when the after-value is in the band (nothing otherwise), name,
   `before → **after**`, a thin track with the band as a tone, before as a ring, after as a dot. Under it
   "İdeal 115–130°". If the after-value crosses the wide band, a triangle and the calm note.
4. "Ölçüler": the three raw rows, same row style, no track.
5. The caveat line (`analysis.caveat`), then the two buttons (Pafta indir, Dışa aktar).

## Lines on the head

| State | Profile view | Front or below view |
|---|---|---|
| Default, "Ölçüm çizgileri" on | nasofrontal and nasolabial: two segments each, angle at the vertex | alar width and intercanthal, mm |
| Hover on a panel row (mouse) | only that measure's lines, thicker | same |
| "Profil dengesi" on | E-line and zero meridian dashed in `--lav-dark`, chin distance and E value as text | none |

- Before: dashed `--mid`. After: solid `--ink`, 1.6 px (2.2 px when focused). Text 13 px 500 with a 4 px
  stroke in `--bg` behind it. No accent on lines.
- Hover on a row whose view does not match flies the camera to `right90` or `front` (520 ms ease-out);
  leaving the list flies back, like the view buttons. Tap (touch) toggles the focus and stays.
- Curtain mode clips each side's lines to its half.
- Redraw on every camera move and slider change (`viewer.onFrame`).

## States

| State | What shows |
|---|---|
| No changes yet (`?c=` empty) | Both heads equal, lines still drawn; the panel list is replaced by `compare.noChange` and "Düzenlemeye dön" |
| Landmark missing | Hide the rows that need it. Never show 0 or NaN. |
| Value outside the track | The track widens to include it; the dot never leaves the row |
| Loading | `editor.loading` in the stage, panel empty |
