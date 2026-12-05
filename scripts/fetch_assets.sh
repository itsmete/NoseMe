#!/usr/bin/env bash
# Downloads the model files that need no login into assets/ (gitignored) and checks sha256.
# FLAME 2023 Open needs a login: place assets/flame/flame2023_Open.pkl by hand (see README, Setup).
# Total download is about 115 MB. Safe to run again: files that are already there are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="${NOSEME_ASSETS:-$ROOT/assets}"  # set NOSEME_ASSETS to share one folder between worktrees

# SMIRK repo (MIT code, FLAME-derived files under the MPI license), pinned to a commit.
SMIRK=https://raw.githubusercontent.com/georgeretsi/smirk/c7de404c4389f073906a6db1adabf62efcea3f35/assets

# MediaPipe repo (Apache-2.0), pinned to the last commit that touched the canonical face model.
MEDIAPIPE=https://raw.githubusercontent.com/google-ai-edge/mediapipe/a908d668c730da128dfa8d9f6bd25d519d006692

# fetch <path under assets/> <url> <sha256> <replace|keep>
#   replace: a file with another hash is replaced by the pinned download.
#   keep:    an existing file is never touched (a hand-placed official FLAME file wins).
fetch() {
  local rel="$1" url="$2" sha="$3" mode="$4" dest="$ASSETS/$1"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    if [[ "$(sha256sum "$dest" | cut -d' ' -f1)" == "$sha" ]]; then
      echo "ok       $rel (sha256 matches)"
      return
    fi
    if [[ "$mode" == keep ]]; then
      echo "kept     $rel (already present, sha256 differs from the pinned SMIRK copy)"
      return
    fi
    echo "replace  $rel (sha256 differs)"
  fi
  echo "download $rel"
  curl -fL --retry 3 --retry-delay 2 -sS -o "$dest.part" "$url"
  local got
  got="$(sha256sum "$dest.part" | cut -d' ' -f1)"
  if [[ "$got" != "$sha" ]]; then
    rm -f "$dest.part"
    echo "ERROR: sha256 mismatch for $rel: expected $sha, got $got" >&2
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "ok       $rel"
}

fetch mediapipe/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff replace
fetch mediapipe/canonical_face_model.obj \
  "$MEDIAPIPE/mediapipe/modules/face_geometry/data/canonical_face_model.obj" \
  8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618 replace
fetch mediapipe/selfie_multiclass_256x256.tflite \
  https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite \
  c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0 replace
fetch face_parsing/resnet34_v2.pt \
  https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.pt \
  1bb54e3f6a3a99d24d6c3beabf5b0c3a3837409dc261dd0bfb510f71ab4243e5 replace
fetch flame/FLAME_masks.pkl "$SMIRK/FLAME_masks/FLAME_masks.pkl" \
  ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492 keep
fetch flame/head_template.obj "$SMIRK/head_template.obj" \
  dd5bfbce75adb99b1963f43bca7ec3557bd4a7321f8fc515f4100599e80d99f2 keep
fetch flame/mediapipe_landmark_embedding.npz "$SMIRK/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz" \
  8863363013fc6fe3752d4318ea02a1784970200616a54b785920cdd0568816fc keep

if [[ ! -f "$ASSETS/flame/flame2023_Open.pkl" ]]; then
  echo
  echo "MISSING  flame/flame2023_Open.pkl: log in at https://flame.is.tue.mpg.de/, download FLAME 2023"
  echo "         (the Open version) and copy flame2023_Open.pkl to $ASSETS/flame/"
fi
