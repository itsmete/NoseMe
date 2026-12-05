#!/usr/bin/env python3
"""Turn a raw phone dump into data/dev/<person>/ (layout and rules: docs/DATASET.md).

Offline. Writes only under data/. Drops ALL EXIF (GPS!), keeps focal and size in meta.json.
  uv run python scripts/dataset/intake.py --src data/raw/dump1 --person p01 --consent \
      --front IMG_1.HEIC --right45 IMG_2.HEIC --left45 IMG_3.HEIC --video IMG_6.MOV
"""

import argparse
import datetime as dt
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from PIL import Image, ImageCms, ImageOps
except ImportError:
    sys.exit("Pillow is missing. run with: uv run python scripts/dataset/intake.py")
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"  # tests point this elsewhere
VIEWS = ("front", "right45", "left45", "right90", "left90")
MAX_SIDE, QUALITY = 2048, 95
EXIF_IFD, FOCAL_35MM, FOCAL = 0x8769, 0xA405, 0x920A
FIELDS = ("consent_date", "taken_by", "phone_model", "light", "glasses_removed", "notes")


class IntakeError(Exception):
    pass


def inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def process_photo(src: Path, dst: Path) -> dict:
    try:
        im = Image.open(src)
        im.load()
    except Exception as e:
        hint = " HEIC needs pillow-heif. run with: uv run python scripts/dataset/intake.py"
        raise IntakeError(f"cannot read {src.name}: {e}.{'' if pillow_heif else hint}") from e
    ifd = im.getexif().get_ifd(EXIF_IFD)
    f35, focal, icc = ifd.get(FOCAL_35MM), ifd.get(FOCAL), im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    original = list(im.size)
    if icc and im.mode == "RGB":  # phones shoot Display P3, the output has no profile
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, profile, ImageCms.createProfile("sRGB"))
        except (ImageCms.PyCMSError, OSError):
            pass
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        k = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)
    clean = Image.frombytes("RGB", im.size, im.tobytes())  # fresh image: no metadata follows
    clean.save(dst, "JPEG", quality=QUALITY, subsampling=0, optimize=True)
    with Image.open(dst) as saved:  # prove it, do not trust it
        left = [k for k in ("exif", "icc_profile", "xmp", "comment") if k in saved.info]
        if left or len(saved.getexif()):
            dst.unlink()
            raise IntakeError(f"metadata left in {dst.name} ({left}); file removed")
    return {
        "original_size": original,
        "size": list(clean.size),
        "focal_35mm": int(f35) if f35 else None,
        "focal_mm": round(float(focal), 2) if focal else None,
    }


def copy_video(src: Path, dst: Path) -> dict:
    """Video metadata can hold the location, audio can hold names. Remux without both."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copyfile(src, dst)
        return {"metadata_stripped": False}
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-an"]
    cmd += ["-map_metadata", "-1", "-map_metadata:s:v", "-1", "-map_chapters", "-1"]
    cmd += ["-c", "copy", str(dst)]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if done.returncode:
        dst.unlink(missing_ok=True)
        raise IntakeError(f"ffmpeg failed on {src.name}: {done.stderr.strip()[-300:]}")
    return {"metadata_stripped": True}


def intake(a: argparse.Namespace) -> None:
    if not re.fullmatch(r"p\d{2,3}", a.person):
        raise IntakeError("--person must be a code like p01, never a name")
    out_root = Path(a.out) if a.out else DATA_ROOT / "dev"
    if not inside(out_root, DATA_ROOT):
        raise IntakeError(f"refusing to write outside {DATA_ROOT}: {out_root}")
    src = Path(a.src)
    files = {}
    for key in (*VIEWS, "video"):
        if name := getattr(a, key):
            files[key] = src / name
            if not inside(files[key], src) or not files[key].is_file():
                raise IntakeError(f"--{key}: {name} is not a file inside {src}")
    if not files:
        raise IntakeError("nothing to do: map files with --front, --right45, ... --video")
    if len({f.resolve() for f in files.values()}) < len(files):
        raise IntakeError("one file is mapped to two views")

    pdir = out_root / a.person
    meta_path = pdir / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not (a.consent or old.get("consent")):
        raise IntakeError("no consent, no photos. Ask the person first, then pass --consent")
    meta = {"person_id": a.person, "consent": True, **dict.fromkeys(FIELDS), "photos": {}}
    meta |= {"video": None} | old
    meta["consent_date"] = a.consent_date or old.get("consent_date") or dt.date.today().isoformat()
    meta |= {k: v for k in FIELDS if (v := getattr(a, k, None)) is not None}
    pdir.mkdir(parents=True, exist_ok=True)
    try:  # a mapped view that exists is replaced
        for key, f in files.items():
            if key == "video":
                meta["video"] = {"file": f.name, **copy_video(f, pdir / "video.mp4")}
                continue
            info = process_photo(f, pdir / f"{key}.jpg")
            meta["photos"][key] = {"file": f.name, "declared_view": key, "measured_view": None,
                                   "measured_yaw_deg": None, **info}
    finally:  # meta.json always matches what is on disk
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    print(f"{a.person} -> {pdir}")
    for view, p in meta["photos"].items():
        print(f"  {view:8} {p['file']} {p['original_size']} -> {p['size']} f35={p['focal_35mm']}")
    if v := meta["video"]:
        print(f"  video    {v['file']}  " + ("metadata and audio removed" if v["metadata_stripped"]
              else "WARNING copied as is, may hold the location. Install ffmpeg, rerun"))
    todo = [v for v in VIEWS[:3] if v not in meta["photos"]]
    todo += [k for k in FIELDS[:-1] if meta[k] is None]
    print("  still to do:", ", ".join(todo) or "nothing")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, help="raw dump folder, e.g. data/raw/dump1")
    p.add_argument("--person", required=True, help="code like p01, never a name")
    for key in (*VIEWS, "video"):
        p.add_argument(f"--{key}", metavar="FILE", help="file name inside --src")
    p.add_argument("--out", help="default: data/dev. Must be inside data/")
    p.add_argument("--consent", action="store_true", help="the person agreed, before shooting")
    p.add_argument("--consent-date", help="YYYY-MM-DD, default today")
    p.add_argument("--taken-by")
    p.add_argument("--phone-model")
    p.add_argument("--light", help="free text, e.g. 'window, overcast'")
    p.add_argument("--glasses-removed", action=argparse.BooleanOptionalAction)
    p.add_argument("--notes")
    return p


def main(argv=None) -> int:
    try:
        intake(parser().parse_args(argv))
    except IntakeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
