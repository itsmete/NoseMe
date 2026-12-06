# ML interface v1.0

Status: frozen when PR for issue 2 merges. A change needs a PR, MC's OK and a comment on issues 15 to 19.
The JSON schemas in `shared/contracts/` are part of this contract. Each has a valid example in
`shared/contracts/fixtures/`.

## 1. Units and head frame

| Rule | Value |
|---|---|
| JSON files | millimeters and degrees |
| `head.glb` | meters (glTF rule). Multiply by 1000 to get the JSON units. |
| Axes | Right-handed. +Y up. The face looks toward +Z. +X points to the person's left. |
| Origin | Midpoint of the two tragion points (front of the ear canals) |
| Level | Eye corners level along X. Frankfurt plane (tragion to lower eye rim) is the XZ plane. |
| Vertex order | Indices in every JSON file refer to `head.glb`, mesh 0, primitive 0, POSITION accessor. Vertices split at UV seams carry the same weights, so the surface never cracks. The first 5118 vertices are FLAME's 5023 split at the UV seams, in the same order on every head. Vertices after them (added hair) sit in the same mesh and primitive, with UVs and normals, and are never in `landmarks.json` or `tools.json`. `tools.json` `mesh.vertex_count` is the GLB's full count. |

## 2. Python API (`noseme_ml`)

```python
from noseme_ml import CaptureSet, check_photos, reconstruct, warmup

capture = CaptureSet(front=..., right45=..., left45=...,      # required, image paths
                     right90=None, left90=None, video=None,   # optional
                     extras=[])                               # optional photos from any angle
warmup()                          # loads models on the GPU once; call at API start
qc = check_photos(capture)        # QCReport, under 1 s; .model_dump() matches qc.schema.json
result = reconstruct(capture, out_dir, on_progress=None)      # ReconstructionResult
```

| Item | Rule |
|---|---|
| Views | `right45` shows the person's right cheek, `left45` the left cheek, `right90` and `left90` the profiles. |
| Extras | `extras` is a list of image paths, any number, from any angle. `reconstruct` places every input (slots, extras, video frames) by its measured angle, never by its slot name or its place in the list. An extra can only give warnings (`extra_no_face`, `extra_duplicate`), never an error. In `qc.json` an extra has `view` `"extra"` and `extra_index`, its 0-based place in `extras`. The three slots shape the head; extras and video frames are posed on it and feed the texture. At most 12 of them are used in one job, extras and video frames together, chosen to spread the angles; the rest are listed in `inputs.items` with `used` false and `reason` `duplicate` (its angle is already covered). |
| Measured angle | `yaw_deg`, `pitch_deg` and `roll_deg` in `report.json` `inputs.items` say where the camera stands around the head, in the head frame of section 1, read from the fitted camera (`noseme_ml.landmarks.pose.camera_angles`). Yaw is the azimuth of `views.json`: 0 in front, negative when the person's right side faces the camera. Pitch is the camera's elevation above the Frankfurt plane, positive from above. Roll is how far the head's +Y is turned in the image, positive counter-clockwise. |
| Angle in `qc.json` | A quick estimate from MediaPipe's face transform, before any fit: good enough to place a photo and to warn, not the fitted angle. Yaw and roll have the signs above. Pitch there is positive when the nose points up, which is a camera below the face: the opposite sign of the row above, and measured from MediaPipe's face axes, not from the Frankfurt plane. |
| `report.json` inputs | `inputs.video_frames_used` counts the video frames in the fit. `inputs.items` lists every photo and frame looked at: `source`, `extra_index` or `frame` and `time_s`, the three angles, `used`, and when it was not used a `reason` code (`no_face`, `multiple_faces`, `duplicate`, `blurry`, `dark`, `bright`, `out_of_frame`, `occluded`, `blink`, `angle_unknown`). The web shows its own Turkish line for each code. |
| Swapped slots | The pipeline trusts the measured head angle. Swapped left and right photos are fixed, with an `info` warning. |
| `on_progress(stage, fraction)` | `stage` is one of `qc`, `landmarks`, `fit`, `nose`, `texture`, `tools`, `export`. `fraction` goes 0 to 1 inside the stage. Called at least once per second while a stage runs. |
| Cancel | `on_progress` may raise any exception to cancel. `reconstruct` stops at that call, frees GPU memory and re-raises the same exception unchanged. `out_dir` may hold partial files: the caller deletes it. |
| Empty slots | Every `CaptureSet` field may be `None`. `check_photos` reports `missing_photo` (error) for each empty required slot and checks the rest. `reconstruct` raises `PhotoRejected` when a required slot is empty. |
| Errors | `PhotoRejected(qc_report)` when a warning has severity `error`. `ReconstructionError(stage, message)` for anything else. Messages are plain Turkish, safe to show. |
| Concurrency | One `reconstruct` at a time per process (one GPU). The API queues jobs. |
| Files | Reads only the given paths. Writes only inside `out_dir`. Sends nothing over the network. |
| Inputs | JPEG, PNG or HEIC up to 20 MB each. Video MP4 or MOV up to 15 s and 100 MB. |

## 3. Output folder

| File | What | Schema |
|---|---|---|
| `head.glb` | Unedited textured head. One mesh, one material, base color texture embedded. | glTF 2.0 |
| `head.obj`, `head.mtl`, `texture.png` | The same model for the OBJ export | - |
| `tools.json` | Nose tools for this mesh | `tools.schema.json` |
| `landmarks.json` | Named points for measurements and cameras | `landmarks.schema.json` |
| `views.json` | The 6 standard cameras | `views.schema.json` |
| `report.json` | Times per stage, warnings, fit numbers, versions | `report.schema.json` |

Skin relief (additive): the GLB's material may also have a `normalTexture` (scale 1), a second PNG of
the same size or smaller with the skin's pores and fine lines; flat (128, 128, 255) off the skin (hair, eyes,
lips mostly). glTF convention: +Y up the image. The mesh has no TANGENT attribute: three.js derives the
tangents, and its GLTFLoader then sets `normalScale.y` to `-scale`; a material made by the app copies
`normalMap` and that `normalScale` as they are. An app that ignores the normal map sees the same head as
before. The OBJ, MTL and `texture.png` have no normal map.

`check_photos` returns the QC report (`qc.schema.json`). The web app writes the changes list
(`changes.schema.json`). The export is `head.glb` (unedited) plus the changes list, as the report asks.

## 4. Applying tools

All tools are computed from the base positions `p` (mm) and summed, so their order does not matter:

```
p_final = p + sum over tools t of delta_t(p, value_t)
displace: delta_i = value * weight_i * vector_i                      (mm)
rotate:   delta_i = R(axis, value * weight_i degrees) (p_i - pivot) + pivot - p_i
```

- `value` is the slider value in the tool's `unit`. Vertices not listed in `indices` do not move.
- Symmetric width tools already split the change between both sides, so the measured width changes by
  `value` mm.
- Recompute normals after applying. Python reference: `noseme_ml.tools.apply_tools`. The web app must match
  the golden fixtures in `shared/contracts/fixtures/tools_golden_*.json` within 0.01 mm.

## 5. Tool ids

| id | Turkish label | Unit | Range | Positive value means | Reference view | Level |
|---|---|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | mm | -4 / +2 | More hump: the dorsum moves out along its normal. Negative takes the hump down. | `right90` | core |
| `tip_projection` | Burun ucu çıkıklığı | mm | ±4 | The tip moves forward, along +Z. | `right90` | core |
| `tip_rotation` | Burun ucu kalkıklığı | deg | ±15 | The tip turns up and the nasolabial angle opens. In the head frame this is a rotation about -X. | `right90` | core |
| `tip_width` | Burun ucu genişliği | mm | -3 / +1 | The tip gets wider. | `front` | core |
| `alar_base_width` | Kanat tabanı genişliği | mm | -4 / +2 | The alar base gets wider. | `below` | core |
| `dorsum_width` | Burun sırtı genişliği | mm | ±2 | The dorsum gets wider. | `front` | core |
| `radix_height` | Burun kökü | mm | ±3 | The radix (nasion) moves forward, along +Z. | `right90` | extra |
| `nose_length` | Burun uzunluğu | mm | ±5 | Longer: the tip moves away from the nasion. | `right90` | extra |
| `columella_show` | Delikler arası köprü | mm | ±3 | More columella shows in profile: it moves down. | `right90` | extra |
| `alar_flare` | Kanat açıklığı | mm | ±2 | The nostril wings flare out more. | `below` | extra |
| `deviation_fix` | Eğrilik düzeltme | percent | 0 / 100 | 0 keeps the nose as it is. 100 puts it fully on the face midline. | `front` | extra |
| `supratip_break` | Uç üstü çukurluğu | mm | ±2 | A deeper dip just above the tip. | `right45` | extra |

## 6. Landmarks and measurements

`landmarks.json` names these points: `glabella`, `nasion`, `rhinion`, `supratip`, `pronasale`,
`columella`, `subnasale`, `alar_left`, `alar_right`, `alar_crease_left`, `alar_crease_right`,
`labrale_superius`, `pogonion`, `endocanthion_left`, `endocanthion_right`, `tragion_left`,
`tragion_right`. After tools, read the moved position by `index`.

| Measurement | Formula |
|---|---|
| Nasofrontal angle | angle at `nasion` between `glabella` and `pronasale`, in the YZ plane |
| Nasolabial angle | angle at `subnasale` between `columella` and `labrale_superius`, in the YZ plane |
| Tip projection | distance from `alar_crease` midpoint to `pronasale`, along Z |
| Nose length | distance from `nasion` to `pronasale` |
| Alar base width | distance between `alar_crease_left` and `alar_crease_right` |

## 7. Standard views

`views.json` holds `front`, `right45`, `left45`, `right90`, `left90`, `below`. Same field of view and
distance for all; before and after are drawn with the same camera. Positions in mm; divide by 1000 for
the GLB scene.

## 8. QC warning codes

| Code | Severity | Turkish text (`message`) |
|---|---|---|
| `missing_photo` | error | Zorunlu fotoğraf eksik: {view}. |
| `unsupported_file` | error | Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin. |
| `no_face` | error | Bu fotoğrafta yüz bulunamadı. |
| `wrong_pose` | error | Bu fotoğraftaki baş açısı {measured}°. Bu alan için yaklaşık {expected}° gerekli. |
| `multiple_faces` | warning | Fotoğrafta birden fazla yüz var. En büyük yüz kullanıldı. |
| `swapped_sides` | info | Sağ ve sol çapraz fotoğraflar yer değiştirmiş. Düzelttik. |
| `blurry` | warning | Fotoğraf bulanık. Daha net bir fotoğraf sonucu iyileştirir. |
| `too_dark` | warning | Fotoğraf çok karanlık. Daha aydınlık bir yerde çekin. |
| `too_bright` | warning | Fotoğraf çok parlak. Doğrudan ışıktan kaçının. |
| `uneven_light` | warning | Işık yüzün bir tarafında çok güçlü. Eşit ışık kullanın. |
| `face_too_small` | warning | Yüz kadrajda küçük. Telefonu biraz yaklaştırın. |
| `low_resolution` | warning | Fotoğraf çözünürlüğü düşük. |
| `not_neutral` | warning | Yüz ifadesi nötr değil. Ağız kapalı, rahat bir ifade kullanın. |
| `glasses` | warning | Gözlük var gibi görünüyor. Gözlüksüz çekin. |
| `forehead_covered` | warning | Alın saçla kapalı olabilir. Saçı geri alın. |
| `video_unusable` | info | Video kullanılamadı. Model yalnız fotoğraflardan üretildi. |
| `extra_no_face` | warning | Bu ek fotoğrafta yüz ya da baş açısı bulunamadı. Fotoğraf kullanılmadı. |
| `extra_duplicate` | warning | Bu ek fotoğraf başka bir fotoğrafla neredeyse aynı. Kullanılmadı. |
