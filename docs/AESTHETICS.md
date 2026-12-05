# Rhinoplasty aesthetics: face effects and differentiators

Status: research input for issues #10, #13, #18, #19 and the deck (#20). Written 5 Dec 2026 for issue #64.
Numbers carry a source in brackets (list in §9). "Unverified" means we saw only an abstract or a summary,
or the number is our own engineering default, not a measured value.

## 0. In short

- The organizer's point is right and well documented: the nose shares skin, muscle and attachments with the
  upper lip and the cheek. Tip changes move the upper lip [3, 4]; alar base changes move the cheek-lip
  junction [5]; the skin follows the framework only in part [6].
- We can show this **without a contract change**: a tool may already move any vertex set (§4 of
  `docs/ML_INTERFACE.md`). Add an attenuated "response zone" on the lip and perialar cheek to the tools
  that couple, and the mm diff map (F16) shows color beyond the nose. That is the visible proof.
- Every classic aesthetic measure surgeons use can be computed from the 17 landmarks we already export,
  in our head frame (Frankfort plane = XZ). An analysis panel with ideal bands is web-only work.

## 1. What "the face changes too" means

| Mechanism | What happens | Evidence |
|---|---|---|
| Skin redraping | The skin envelope settles on the new framework over months, but only partly: about 25 % of the framework change shows at the nasion, about 60 % on the bridge, 40 to 43 % at the supratip and lower nose. Thick skin hides small changes and can leave supratip fullness (pollybeak). | [6] (abstract only, 98 patients), [7, 8] |
| Shared muscle and attachments | Depressor septi nasi and orbicularis oris tie the tip to the upper lip: a strong muscle pulls the tip down and shortens the lip on smiling [9]. Tip support and rotation change upper lip length and projection [3, 4]. | [3, 4, 9] |
| Shared base | Alar base excision lifts the alar crease (cheek) and flattens the cheek-to-lip transition [5]. | [5] (cadaver, n = 7) |
| Perception | A smaller nose makes the chin and lips look stronger; a weak chin makes the nose look bigger. Surgeons treat nose and chin together ("profileplasty"). 40 to 58 % of rhinoplasty patients have a small chin [10, 11]. | [10, 11] |

**"The face tightens"** (yüz gerginleşir) most likely means one of: (a) after a reduction the skin contracts
onto a smaller framework, so the midface looks tauter; (b) more tip support or rotation lifts the upper lip,
which looks shorter and firmer; (c) alar base narrowing lifts and flattens the perialar cheek. All three are
covered by the coupling in §2. Unverified: MC could ask the organizer one question to confirm which he means.

## 2. Response per tool

Our sliders set the **visible skin change** in mm (spec 6.3: the value is what changes on the model). The
literature mostly reports skin response to a framework change. So on stage: "the slider shows the result, not
the amount the surgeon removes; under thick skin the surgeon removes more for the same result" [6].

"Couple" = vertices outside the nose mask that the tool also moves, with weight `w` fading to 0 over
radius `r` (geodesic from the nose mask edge). Defaults are our engineering choice unless a source is given.

| Tool | What else moves (literature) | Number | Couple (default) |
|---|---|---|---|
| `dorsal_hump` | Nasal sidewalls to the nasofacial groove; nasion responds weakly; supratip fullness under thick skin | Response 25 % nasion, about 60 % bridge [6] | Sidewall into medial cheek, `w` 0.15, `r` 8 mm. Keep the radix fade wide. |
| `tip_projection` | Upper lip projection follows the tip: more tip, more lip; less tip, the lip drops a little | 18 of 20 patients had more lip projection [4]; magnitude not given | Upper lip from subnasale to the vermilion border, +Z, `w` 0.3 at subnasale to 0 at `labrale_superius` (unverified magnitude) |
| `tip_rotation` | Nasolabial angle opens about one to one; upper lip length grows | +0.05 mm upper lip length per degree of nasolabial angle [3]: ±15° gives ±0.75 mm | Subnasale and lip root in the same rotation with `w ≈ 0.05 / (0.01745 · r_pivot)`; about 0.25 at 12 mm from the pivot |
| `tip_width` | Mostly lobule and soft triangle only | none | none |
| `alar_base_width` | Alar crease and perialar cheek lift; cheek-lip transition flattens; tip deprojects a little | 2 / 4 / 6 mm excision: crease up 0.87 / 1.25 / 1.96 mm; transition angle +26.6° at 6 mm; tip −0.54 mm at 6 mm [5] | Perialar cheek and lateral upper lip: medial `w` 0.25 and +Y 0.3 mm per mm narrowing, `r` 8 mm |
| `dorsum_width` | Osteotomies narrow the bony vault; medial cheek next to it follows a little | none found | Nasofacial junction `w` 0.1, `r` 6 mm |
| `radix_height` | Nasofrontal angle; lower glabella; perceived eye spacing | Nasion response about 25 % [6]; nasion skin thickest, 3.96 mm [7] | Glabella `w` 0.1, medial canthal skin 0.05, `r` 10 mm |
| `nose_length` | As tip rotation: subnasale moves, so the upper lip changes length | as [3] | Same lip zone as `tip_rotation`, opposite sign |
| `columella_show` | Columella-lip junction and subnasale; nasolabial angle | none found | Subnasale and lip root `w` 0.3, `r` 5 mm |
| `alar_flare` | As alar base [5] | [5] | Perialar cheek `w` 0.1, `r` 6 mm |
| `deviation_fix` | Nothing outside the nose. Many deviated noses sit in an asymmetric face; we do not straighten the face. | none | none |
| `supratip_break` | Thick supratip skin limits it (pollybeak) | Tip skin 3.32 mm [7] | none |

**Skin thickness.** CT, 60 adults: nasion 3.96, rhinion 1.86, tip 3.32, columella 3.32 mm [7]. Thickest at the
nasion, thinnest at the rhinion [8]. Men and non-Caucasian patients tend to have thicker skin (ultrasound
studies, unverified). Thick skin at the tip goes with poorer tip results (unverified). To model it without
breaking the "slider = mm" rule: keep the value at the control point and widen the fall-off (thin ×0.8,
medium ×1.0, thick ×1.4 radius), and shorten the tip-definition ranges (`tip_width`, `supratip_break`) for
thick skin. This needs a contract change (§4, F).

## 3. Aesthetic measures surgeons use

All in our head frame: +Y up, face toward +Z, Frankfort plane = XZ (`docs/ML_INTERFACE.md` §1).
"Now" = computable from the 17 landmarks in `landmarks.json` today.

| Measure | Definition with our landmarks | Ideal | Turkish data | Now |
|---|---|---|---|---|
| Nasofrontal angle | at `nasion`, `glabella` to `pronasale` (already §6) | 115–130° [12] | M about 124°, F higher [13]; another Anatolian sample 138.5° M / 141.6° F, other method [14] | yes |
| Nasolabial angle | at `subnasale`, `columella` to `labrale_superius` (already §6) | M 90–95°, F 100–105° [12] | M about 98°, F higher [13]; 99.5° M / 100.5° F [14] | yes |
| Nasofacial angle | line `glabella`–`pogonion` vs line `nasion`–`pronasale` | 30–40°, 36° ideal [12] | none found | yes |
| Nasomental angle | at `pronasale`, `nasion` to `pogonion` | 120–132° [12] | none found | yes |
| Goode ratio | tip projection (alar crease midpoint to `pronasale`) / `nasion`–`pronasale` | 0.55–0.60 [12]; measured means 0.62–0.64 [12] | none found | yes |
| Simons ratio | `subnasale`–`pronasale` vs `subnasale`–`labrale_superius` | 1 : 1 [15] (unverified) | none found | yes |
| Alar width vs intercanthal | `alar_left`–`alar_right` vs `endocanthion_left`–`endocanthion_right` | about equal in white adults; wider is normal in other groups [12] | none found | yes |
| E-line (Ricketts) | upper lip to line `pronasale`–`pogonion` | upper lip −4 mm, lower lip −2 mm [16] | Turkish adults' lips sit behind the Ricketts norm [17] | upper lip yes; lower lip needs `labrale_inferius` |
| Chin, zero meridian | Z(`pogonion`) − Z(`nasion`): vertical through nasion, perpendicular to Frankfort | about 0 mm in men, slightly behind in women [18] | none found | yes |
| Columella show | `columella` below the alar rim in profile | 2–4 mm [19] | none found | approx. (`columella` vs `alar_*` in Y) |
| Facial thirds, fifths | needs `trichion`, `menton` | equal thirds; nose base within the middle fifth | none found | no (contract change) |

Ideals come from older studies of mostly white faces and vary by sex, age and ethnicity [12]. Show them as
bands, not targets, and let the user pick the band (female, male, Turkish norm). Never infer sex from the face.

## 4. How to build it cheaply

| | Idea | Where | Hours | Contract |
|---|---|---|---|---|
| A | **Coupled response zones** (§2): extend each coupling tool's `indices` with lip and cheek vertices (FLAME masks `lips`, `face`), weights from the table, fade by geodesic distance from the nose mask edge. Diff map then shows the response. | `ml` tools generation, #10 core, #13 extra | 2–3 | none. Golden fixtures unaffected. Rotate tools couple through small rotate weights (table, `tip_rotation`). |
| B | **Aesthetic analysis panel**: the §3 "yes" rows, before → after, ideal band, a small tick when inside. Values go into `changes.json` `measurements_before` / `measurements_after` (free-form objects already). | `web`, #19 | 2–3 | none |
| C | **Plausibility hints**: a calm note when an after-value leaves a wide plausible band, e.g. nasolabial > 120° ("over-rotated"), Goode > 0.67 ("over-projected"), nasofrontal < 105°. Shows spec 6.3 "anatomically reasonable" on screen. | `web`, #18 / #19 | 1 | none |
| D | **Profile balance view**: in `right90`, draw the E-line and the zero meridian through the nasion with the chin distance in mm, before and after. | `web`, #19 | 1–1.5 | none |
| E | **Face response caption** under the diff map: "outside the nose: max 0.75 mm, upper lip" (max delta per FLAME region). | `web`, #19 | 0.5 | none, if the web gets a vertex → region map; else add it to `tools.json` (contract) |
| F | **Skin thickness preset** (thin / medium / thick): wider fall-off, shorter tip ranges. | `ml` + `web` | 3 | yes: three tool sets or a `skin` field in `tools.schema.json` |
| G | **Chin projection tool** (mm, ±6) for profileplasty | `ml` + `web` | 3 | yes: new id in the tool enums of `tools.schema.json` and `changes.schema.json`; outside the spec's nose scope |
| H | Facial thirds and fifths overlay | `web` | 1.5 | yes: `trichion`, `menton`, `labrale_inferius` in `landmarks.schema.json` |
| I | A single "harmony score" | `web` | 1 | none, but **not advised**: a beauty score invites jury questions on ethics; "6 of 8 measures in range" is safer |

## 5. What simulators show and get wrong

| Tool | What it shows | Notes |
|---|---|---|
| Canfield Vectra 3D + Sculptor, Mirror | 3D capture in clinic, morph the nose, before and after, profile angles | Needs a camera rig. A blinded panel preferred the real result over the Vectra simulation in 77.5 % of cases; the real tip came out more projected than simulated; rotation matched [20]. |
| Crisalix (web, 3D from photos) | Patient-facing 3D preview | Higher simulation accuracy went with higher patient satisfaction (38 patients) [21]. |
| 2D morphing on photos | Profile only | Simulated and real columella-tip angles differed (36 patients) [22]; no base or oblique views. |

Common gaps we can turn into strengths: they move the nose only (no lip or cheek response); they oversell
tip definition under thick skin; frontal and base views are weak [23]. Reviews say a simulation must not look
better than what surgery can do, and that a patient who keeps asking for changes may need a body dysmorphic
disorder screen [23]. Surgeons talk in angles, projection, rotation, dorsal line, supratip break, columella show.

### Glossary for the UI

| Türkçe | English |
|---|---|
| Alın-burun açısı | Nasofrontal angle |
| Burun-dudak açısı | Nasolabial angle |
| Burun-yüz açısı | Nasofacial angle |
| Burun-çene açısı | Nasomental angle |
| Burun ucu çıkıklığı / kalkıklığı | Tip projection / rotation |
| Burun kökü | Radix (nasion) |
| Burun sırtı, kemer | Dorsum, dorsal hump |
| Uç üstü çukurluğu | Supratip break |
| Kolumella görünürlüğü | Columella show |
| Kanat tabanı, kanat-yanak oluğu | Alar base, alar-facial groove |
| Üst dudak boyu / çıkıklığı | Upper lip length / projection |
| Çene ucu, çene çıkıklığı | Pogonion, chin projection |
| Estetik çizgi (E çizgisi) | Ricketts E-line |
| Sıfır meridyeni | Zero meridian |
| Cilt kalınlığı, yumuşak doku | Skin thickness, soft tissue envelope |
| Doku tepkisi, yeniden şekillenme | Soft tissue response, redraping |
| Gagamsı deformite | Pollybeak deformity |
| Profil dengesi, burun-çene uyumu | Profile balance, profileplasty |
| Şişlik, iyileşme | Swelling, healing |
| İdeal aralık | Ideal range |

## 6. Limits to state on stage

- This is a visual simulation, not a prediction of the surgical result (spec 3.2). Swelling, healing and scar
  contraction over 12 months are not modeled.
- Response ratios come from small studies and cadavers; ours are fixed defaults, not fitted to this person.
- Skin thickness is not measured from photos; we assume medium.
- Ideal ranges vary by sex, age and ethnicity; Turkish norms are few and disagree with each other [13, 14].
- Expression and smile (depressor septi nasi [9]) are not modeled: neutral face only.

## 7. Build this (ranked by bonus per hour)

| # | Idea | Points it targets | Hours | Issue, file | Contract change |
|---|---|---|---|---|---|
| 1 | A: coupled lip and cheek response | Organizer's "whole face" extra; B "anatomic"; C diff map shows it | 2–3 | #10, #13, `ml` tools generation | no |
| 2 | B + C: analysis panel with ideal bands and plausibility hints | C measurement lines (F15), D depth | 3–4 | #19, `web` compare | no |
| 3 | D: profile balance view, E-line and chin line | Organizer's "whole face"; C | 1–1.5 | #19, `web` compare | no |
| 4 | E: "face response" caption on the diff map | Makes 1 visible to the jury in a second | 0.5 | #19 | maybe (region map) |
| 5 | G: chin projection tool | Organizer's extra (profileplasty) | 3 | #13, `ml`, `web` | yes |
| 6 | F: skin thickness preset | D depth, honesty | 3 | #10, #18 | yes |
| 7 | H: thirds and fifths | D | 1.5 | #19 | yes |

## 8. Say this on stage

1. "Burun ameliyatında yalnız burun değişmez. Uç kalkınca üst dudak uzar ve öne gelir, kanat tabanı daralınca
   yanak-dudak geçişi yükselir. Araçlarımız bu komşu dokuyu da, yayınlanmış oranlarla, azalarak taşıyor."
2. "Fark haritasında renk burnun dışına da taşıyor: uç 15° kalkınca üst dudak yaklaşık 0,75 mm uzuyor. Bu bilinçli."
3. "Kaydırıcı cildin son hâlini gösterir; kalın ciltte cerrah aynı sonuç için daha fazla doku alır."
4. "Açıları cerrahın diliyle veriyoruz: alın-burun, burun-dudak, burun-yüz, burun-çene, Goode oranı,
   E çizgisi. Her biri için ideal aralık ve önce-sonra değeri var."
5. "Bu bir görsel simülasyon, ameliyat sonucu tahmini değil. Şişlik, iyileşme ve gülümseme modelde yok."

## 9. Sources

1. Spec: `project-report.pdf`, sections 3, 6, 9.
2. `docs/ML_INTERFACE.md` §1, §4, §6.
3. Perkins K, Shah A, Patel A, Steinbacher D. The effect of nasal tip rotation on upper lip length. Aesthet Surg J 2017;37(5):504–510. doi:10.1093/asj/sjw234 (abstract only)
4. Cerrati EW, Dayan SH. Association of increasing nasal tip projection with lip position in primary rhinoplasty. JAMA Facial Plast Surg 2017. PMID 28418453 (abstract only)
5. Gordon AR, Patel A, Schreiber JE, Layke JC, Tepper OM. The impact of alar flare reduction goes beyond just the ala. Plast Reconstr Surg 2023;152(4):755–762. doi:10.1097/PRS.0000000000010311
6. Soft-tissue response to skeletal change in rhinoplasty, 98 patients, 7 zones, 1988. PMID 3347658 (abstract only; authors unverified)
7. Jomah J et al. Nasal skin thickness measurements using computed tomography in an adult Saudi population. Plast Reconstr Surg Glob Open 2019;7(9):e2450. doi:10.1097/GOX.0000000000002450
8. Lessard ML, Daniel RK. Surgical anatomy of septorhinoplasty. Arch Otolaryngol 1985;111(1):25–29 (from memory, unverified)
9. Rohrich RJ et al. Importance of the depressor septi nasi muscle in rhinoplasty. Plast Reconstr Surg 2000;105(1):376–383 (abstract only); PMC8049389
10. Small chin in 58 % of 108 primary rhinoplasty patients (2023), PMID 37430011; 40 % of 170 (2014, citation not checked) (abstracts only)
11. Chin candidacy up to 81 % of 100 rhinoplasty patients, method dependent. PMID 20115968 (abstract only)
12. Ideal nasal angles and ratios (Powell N, Humphreys B. Proportions of the Aesthetic Face, 1984), summarised in https://pmc.ncbi.nlm.nih.gov/articles/PMC7987416 and https://pmc.ncbi.nlm.nih.gov/articles/PMC8767378 (summaries only)
13. Uzun A, Özdemir F. Morphometric analysis of nasal shapes and angles in young adults. Braz J Otorhinolaryngol 2014. https://scielo.br/j/bjorl/a/mLHSJNXFW6KzdPT3SFhgScG/ (summary only)
14. Anatolian nasal angles, 142 adults, 2023. https://dergipark.org.tr/en/pub/anatomy/article/1440962 (summary only)
15. Simons RL. Nasal tip projection, ptosis and supratip thickening. Ear Nose Throat J 1982 (from memory, unverified)
16. Ricketts RM. Esthetics, environment, and the law of lip relation. Am J Orthod 1968;54:272–289 (from memory)
17. Erbay EF, Caniklioğlu CM, Erbay ŞK. Soft tissue profile in Anatolian Turkish adults. Am J Orthod Dentofacial Orthop 2002;121:57–64 (summary only)
18. Gonzalez-Ulloa M, Stevens E. The role of chin correction in profileplasty. Plast Reconstr Surg 1968 (from memory, unverified)
19. Gunter JP, Rohrich RJ, Friedman RM. Classification and correction of alar-columellar discrepancies. Plast Reconstr Surg 1996;97(3):643–648 (from memory)
20. Persing S et al. Three-dimensional imaging in rhinoplasty: a comparison of the simulated versus actual result. Aesthetic Plast Surg 2018. https://www.springermedizin.de/three-dimensional-imaging-in-rhinoplasty-a-comparison-of-the-sim/15781524 (summary only)
21. Three-dimensional simulation accuracy and patient satisfaction with rhinoplasty, 2025. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12493035/ (summary only)
22. 2D simulation vs actual result, 36 patients, 2008. PMID 18439946 (abstract only)
23. Aesthetic rhinoplasty: technique, 3D simulation and outcome assessment. Aesthet Surg J Open Forum 2020. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7954385/
