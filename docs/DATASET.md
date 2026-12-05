# Dataset

Our own dev set: volunteers with consent, plus synthetic FLAME heads (issue 4). Face photos and videos are
personal data: `RULES.md` section 5 and the report, section 10.4, rule everything below.
Status: part 1 (capture guide, folder layout, `intake.py`). Part 2 (`clean.py`, `synth.py`) follows the ML env.

## 1. Folder layout

Everything lives under `data/` (gitignored). Never in Git, a PR, an issue, a log or a screenshot.

| Path | What |
|---|---|
| `data/raw/<anything>/` | Phone dump, untouched. Any folder name, any file names. |
| `data/dev/<person_id>/` | One folder per person. `person_id` is a code: `p` and two or three digits (`p01`). Never a name. |

| File in `data/dev/<person_id>/` | Need | Pose (head turn, camera fixed) | The camera sees |
|---|---|---|---|
| `front.jpg` | yes | 0° | the whole face |
| `right45.jpg` | yes | about 45° | the person's **right** cheek. The nose points to the right of the photo. |
| `left45.jpg` | yes | about 45° | the person's **left** cheek. The nose points to the left of the photo. |
| `right90.jpg` | no | 90° | right profile (sharpens the nose profile) |
| `left90.jpg` | no | 90° | left profile |
| `video.mp4` | no | 5 to 10 s, slow turn from right profile to left profile | |
| `meta.json` | yes | | see section 2 |

The view names follow `docs/ML_INTERFACE.md` section 2. JPEG, long side at most 2048 px, no metadata.

## 2. `meta.json`

```json
{
  "person_id": "p01",
  "consent": true,
  "consent_date": "2026-12-05",
  "taken_by": "MC",
  "phone_model": "iPhone 14",
  "light": "window on the left, overcast, even",
  "glasses_removed": true,
  "notes": "short beard, hair pinned back",
  "photos": {
    "front": {"file": "IMG_4101.HEIC", "declared_view": "front", "measured_view": null,
              "measured_yaw_deg": null, "original_size": [3024, 4032], "size": [1536, 2048],
              "focal_35mm": 26, "focal_mm": 5.7},
    "right45": {"file": "IMG_4104.HEIC", "declared_view": "right45", "measured_view": null, "...": "..."}
  },
  "video": {"file": "IMG_4110.MOV", "metadata_stripped": true}
}
```

| Field | Meaning |
|---|---|
| `consent`, `consent_date` | `true` and the date. Asked before the first photo. `intake.py` refuses without it. |
| `taken_by`, `phone_model`, `light`, `notes` | Free text. `notes`: hair, beard, makeup, anything odd. |
| `glasses_removed` | `true`, `false` or `null` (not set). |
| `photos.<view>.file` | Original file name in the raw dump. |
| `photos.<view>.declared_view` | The view the intake person assigned. |
| `measured_view`, `measured_yaw_deg` | Filled by `clean.py` (part 2). `null` until then. A mismatch with `declared_view` is flagged. |
| `original_size`, `size` | `[w, h]` after EXIF rotation, before and after the downscale. |
| `focal_35mm`, `focal_mm` | From EXIF, `null` if missing. The fitter takes the 35 mm value as its focal start. |
| `video.metadata_stripped` | `false` means ffmpeg was missing and the video was copied as it is. |

`meta.json` holds file names and is personal data too.

## 3. Rules

| Rule | Why |
|---|---|
| Consent first, before the first photo. No consent: no photo, and delete what was taken. | Report 10.4. The Turkish consent line is in section 5. |
| Used only for this event. Not shared, not uploaded, not shown in the portfolio. | Report 10.4 and 10.5. |
| Deleted at the end of the event (6 Dec). Anyone may ask for earlier deletion of their folder. | Report 10.4. Commands in section 7. |
| Never in Git, a PR, an issue, a log or a screenshot. Tests use invented images. | `RULES.md` 5. |
| Never to a cloud service, chat app, e-mail or model. This includes the phone's own backup (iCloud Photos, Google Photos). | `RULES.md` 5, decision 6. |
| No names in file names, folders or `meta.json`. The list "code to person" is on paper only, never in a file. | It is needed only if someone withdraws consent. |

## 4. What a good photo is, and why

| Condition | Why it matters |
|---|---|
| Even, soft light, no strong side light, no flash | Skin texture is baked from the photos. Baked-in shadows look wrong when the head turns. |
| Plain background | Landmark and face-parsing models work cleaner. |
| About 1 m with a helper, or arm length at the very closest | Closer than arm length stretches the nose (perspective). The nose is the point of the product. |
| Face fills at least half of the photo height | More pixels on the nose and skin. |
| Camera fixed at eye height, chin level, only the head turns | Matches the head frame (Frankfurt plane level, `docs/ML_INTERFACE.md` section 1). |
| Neutral face, mouth closed, forehead free, no glasses | The fit assumes a neutral expression. Hair and glasses hide landmarks and texture. |
| Same lens and zoom for all photos of a person | The fitter shares one focal length across views. |
| Back camera, no beauty or portrait mode, no filter. Selfie camera: mirror off. | Filters change the face. A mirrored selfie flips the face, so a crooked nose bends the other way. |

## 5. Çekim rehberi (gönüllüler için)

**Onay.** Çekimden önce kişiye şu cümle okunur. "Evet" denmeden çekime başlanmaz:

> Yüz fotoğraflarımın ve videomun yalnızca bu etkinlikte, adım yazılmadan bir kodla saklanarak kullanılmasına,
> kimseyle paylaşılmamasına, internete yüklenmemesine ve etkinlik sonunda (6 Aralık) silinmesine gönüllü olarak izin veriyorum.

**Hazırlık**

1. **Işık:** Yumuşak ve eşit ışık. Işık kaynağı (pencere ya da lamba) kameranın arkasında olsun, yüzünüzü karşıdan aydınlatsın. Güçlü yan ışık, doğrudan güneş, flaş ve arkadan ışık (pencereye sırtınız dönük) olmasın. Yüzün yarısı gölgede kalmasın.
2. **Arka plan:** Sade, açık renk bir duvar.
3. **Yüz:** Gözlük yok. Alın tamamen açık (saç geriye alınmış, kakül ve şapka yok); profilde kulak da açık olsun. Ağız kapalı, ifade nötr (gülümsemeyin). Gözler objektife bakar.
4. **Telefon:** Arka kamera, dikey tutulur. Güzelleştirme, filtre, portre modu, flaş ve dijital zoom kapalı. Aynı kişinin bütün fotoğraflarında aynı lens ya da zoom. Ön kamera kullanılacaksa "aynala" ayarı kapalı olsun.
5. **Mesafe ve yükseklik:** Yardımcı, telefonu göz hizasında ve sabit tutarak yaklaşık 1 metreden çeker (sehpa daha iyi). Yardımcı yoksa kol boyu; daha yakın olmayın, burun olduğundan büyük çıkar. Baş (saçtan çeneye) fotoğraf yüksekliğinin en az yarısını kaplasın. Küçük kalıyorsa yaklaşmayın, 2x mercek kullanın.
6. **Duruş:** Dik oturun. Çene yere paralel (yukarı ya da aşağı bakmayın, başı yana yatırmayın). Telefon ve omuzlar yerinde kalır, yalnızca baş döner.

**Pozlar** (her poz için 2 ya da 3 fotoğraf; çekim anında 1 saniye kıpırdamayın)

1. **Ön (0°):** Yüzünüz tam kameraya dönük.
2. **Sağ çapraz (~45°):** Başınızı yavaşça, ön ile profil arasında yarı yola kadar çevirin. Burnunuz fotoğrafın **sağına** baksın, kamera **sağ** yanağınızı görsün (yani başınız kendi sol omzunuza doğru döner). İki göz de görünür.
3. **Sol çapraz (~45°):** Ters yöne çevirin. Burnunuz fotoğrafın **soluna** baksın, kamera **sol** yanağınızı görsün (başınız kendi sağ omzunuza doğru döner).
4. **Sağ profil (90°, isteğe bağlı):** Burnunuz tam fotoğrafın sağına baksın. Kamera yalnızca **sağ** kulağınızı ve tek gözünüzü görür. Gözler başınızın baktığı yöne bakar.
5. **Sol profil (90°, isteğe bağlı):** Aynısı, sol tarafa.
6. **Video (5 ile 10 sn, isteğe bağlı):** Sağ profille başlayın. Başınızı yavaşça ve eşit hızda önce kameraya, sonra sol profile çevirin. Telefon sabit, göz hizasında, dikey. Konuşmayın, gülmeyin.

**Bitiş**

7. **Kontrol:** Fotoğraflara bakın: bulanık mı? Alın ve yüz tam görünüyor mu? Sert gölge ya da parlama var mı? Sağ ve sol doğru mu (sağ pozlarda burun fotoğrafın sağına bakar)? Sorun varsa hemen tekrar çekin.
8. **Gönderme yok:** WhatsApp, e-posta ve bulut (iCloud, Google Fotoğraflar) kullanılmaz; telefonda bulut yedekleme kapalı olsun. Dosyalar kabloyla bilgisayara aktarılır, sonra telefondan ("Son silinenler" dahil) silinir.

## 6. Intake

Raw dump to `data/dev/<person_id>/`. It runs offline and writes only under `data/`.

```bash
uv run python scripts/dataset/intake.py --src data/raw/dump1 --person p01 --consent \
  --taken-by MC --phone-model "iPhone 14" --light "window, overcast" --glasses-removed \
  --front IMG_4101.HEIC --right45 IMG_4104.HEIC --left45 IMG_4107.HEIC --video IMG_4110.MOV
```

Without the project env (issue 3) use `uv run --with pillow --with pillow-heif python scripts/dataset/intake.py ...`.
Run it again later with other flags to add or replace views. `meta.json` keeps the rest.

| Step | What |
|---|---|
| Photos | EXIF rotation applied. **All** EXIF dropped (GPS too) and checked after writing. Only the 35 mm focal length and the original size go to `meta.json`. Converted to sRGB. HEIC becomes JPEG (quality 95). Long side at most 2048 px. |
| Video | Metadata can hold the location (iPhone: `com.apple.quicktime.location.ISO6709`) and audio can hold names. With ffmpeg the script runs `ffmpeg -map_metadata -1 -c copy` and drops the audio (`-an`). Without ffmpeg it copies the file as it is and warns: do the ffmpeg step by hand. |
| Refuses | `--out` outside `data/`. A `--person` that is not a code. No `--consent` (first run). One file for two views. |

## 7. Checklists

**Intake person**

- [ ] Consent line read, answer "yes", date noted. Person gets the next code. Code list on paper only.
- [ ] Phone cloud backup is off. Dump copied by cable to `data/raw/<folder>/`. Then deleted from the phone, "Recently deleted" too.
- [ ] Photos looked at locally: sharp, even light, forehead free, no glasses, mouth closed, sides right.
- [ ] Best file chosen per view. Intake run. Summary says `missing views: none` and `still to do: nothing`. `focal35` is not `None`.
- [ ] Outputs opened: `right45.jpg` shows the right cheek, the nose points to the right.
- [ ] `notes` filled in `meta.json`. Raw folder deleted once the outputs are checked.
- [ ] At least 3 people collected (issue 4).

**End of the event (6 Dec, after the last demo)**: delete `data/dev`, `data/raw`, `outputs` and `runs` on this
laptop, the phone copies and the paper code list, then tell MC.

```bash
rm -r data/dev data/raw outputs runs
```

## 8. Synthetic set (issue 223)

Thousands of invented FLAME heads with known truth, to measure the fitter's accuracy in mm (numbers:
`docs/EVAL.md`). No real person is in it. It is still FLAME-derived data under the FLAME license, so it lives
only under `data/synth/` (gitignored) and never in Git, a PR or an issue.

```bash
export NOSEME_ASSETS=<assets folder>
env -u LD_LIBRARY_PATH uv run python -m noseme_ml.eval.dataset make --heads 5000 --seed 0 --out data/synth/v1
```

| File in `data/synth/<name>/` | What |
|---|---|
| `manifest.json` | Seed, head count, conditions, image size, focal, code version (Git commit), torch version, device. |
| `heads.npz` | Per head: shape and expression coefficients, the true camera of each view, and the noisy 2D landmarks as MediaPipe would report them (478 points, pixels). About 21 kB a head, 100 MB for 5000. |

Vertices are not stored. `load(path).scene(i, world)` rebuilds them from the coefficients, exactly on the
same device type (CPU against GPU differ by under 1e-4 px and 1e-4 mm), and hands the photos to the fitter as
`ViewObservation`s. A head with 3 views has NaN in its last two slots.

| Condition | Values | How |
|---|---|---|
| Landmark noise | 0.5, 1.5, 3 px | Cell of the head: `i % 24` goes round noise, bias, focal, views, so any 24 heads in a row hold every combination once. |
| Landmark bias | 0 or 1 mm | Same cell. A fixed offset per landmark, equal in all views. |
| EXIF focal | given (26 mm) or not | Same cell. The truth always uses 26 mm. |
| Views | 3 (front, right45, left45) or 5 (and both profiles) | Same cell. Cameras 400 mm away, jittered by about 4 degrees. |
| Head size | 0.9 to 1.1, uniform | Drawn per head. Scales the head and its distance. |
| Shape spread | sigma 1 for two thirds; sigma uniform 1 to 2 for the rest | Drawn per head. Wider spread gives unusual noses. |
| Nose distance | mm, stored per head | Mean distance between the head's nose vertices and the mean head's, with the mean head moved rigidly onto the face region and the size taken out. |

Head `i` depends on `(seed, i)` only: a set of 100 is the first 100 heads of a set of 5000.
