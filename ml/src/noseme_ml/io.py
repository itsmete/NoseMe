"""Reading photos: JPEG, PNG and HEIC (iPhone) into RGB arrays, with the EXIF facts the pipeline needs."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pillow_heif
from PIL import Image, ImageOps, UnidentifiedImageError

pillow_heif.register_heif_opener()

EXIF_IFD = 0x8769  # pointer to the Exif sub-directory
FOCAL_LENGTH_IN_35MM_FILM = 0xA405


class UnsupportedImageError(ValueError):
    """The file is not a readable JPEG, PNG or HEIC image (QC code ``unsupported_file``)."""


class LoadedImage(NamedTuple):
    rgb: np.ndarray  # (height, width, 3) uint8, upright
    focal_35mm: float | None  # 35 mm equivalent focal length from EXIF, ``None`` when missing

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def focal_35mm_from_exif(exif: Image.Exif) -> float | None:
    """EXIF ``FocalLengthIn35mmFilm``, or ``None`` when absent or zero (some phones write 0)."""
    try:
        value = exif.get_ifd(EXIF_IFD).get(FOCAL_LENGTH_IN_35MM_FILM)
        focal = float(value) if value is not None else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return focal if focal > 0 else None


def load_image(path: str | Path) -> LoadedImage:
    """Read a photo as an upright RGB uint8 array (EXIF rotation applied) plus its 35 mm focal length.

    Raises ``UnsupportedImageError`` when the file cannot be opened as an image.
    """
    try:
        with Image.open(path) as image:
            focal = focal_35mm_from_exif(image.getexif())
            upright = ImageOps.exif_transpose(image)
            rgb = np.asarray(upright.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise UnsupportedImageError(f"cannot read image: {path}") from exc
    return LoadedImage(np.ascontiguousarray(rgb), focal)
