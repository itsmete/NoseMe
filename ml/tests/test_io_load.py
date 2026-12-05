"""Reading photos: rotation, color modes, HEIC, focal length, bad files. All images are invented."""

import numpy as np
import pytest
from PIL import Image

from noseme_ml.io import UnsupportedImageError, load_image

EXIF_ORIENTATION = 0x0112
EXIF_IFD = 0x8769
FOCAL_35MM = 0xA405


def corner_image(width: int = 40, height: int = 20) -> Image.Image:
    """Red top-left corner on a gray field: shows where the top-left went after a rotation."""
    pixels = np.full((height, width, 3), 100, np.uint8)
    pixels[:5, :5] = (255, 0, 0)
    return Image.fromarray(pixels)


def exif_with(orientation: int | None = None, focal_35mm: int | None = None) -> Image.Exif:
    exif = Image.Exif()
    if orientation is not None:
        exif[EXIF_ORIENTATION] = orientation
    if focal_35mm is not None:
        exif[EXIF_IFD] = {FOCAL_35MM: focal_35mm}
    return exif


def test_plain_png_comes_back_as_rgb_uint8_without_focal(tmp_path):
    corner_image().save(tmp_path / "a.png")
    loaded = load_image(tmp_path / "a.png")
    assert loaded.rgb.shape == (20, 40, 3) and loaded.rgb.dtype == np.uint8
    assert loaded.focal_35mm is None
    assert (loaded.width, loaded.height) == (40, 20)


def test_exif_orientation_6_turns_the_picture_upright(tmp_path):
    # Orientation 6 means: rotate 90 degrees clockwise to display. A 40x20 file becomes 20x40.
    corner_image().save(tmp_path / "a.jpg", quality=100, subsampling=0, exif=exif_with(orientation=6))
    loaded = load_image(tmp_path / "a.jpg")
    assert loaded.rgb.shape == (40, 20, 3)
    assert loaded.rgb[2, -3, 0] > 200  # the red top-left corner is now at the top right
    assert loaded.rgb[2, 2, 0] < 150


def test_focal_length_in_35mm_is_read_from_exif(tmp_path):
    corner_image().save(tmp_path / "a.jpg", exif=exif_with(focal_35mm=26))
    assert load_image(tmp_path / "a.jpg").focal_35mm == 26.0


def test_focal_length_zero_means_unknown(tmp_path):
    corner_image().save(tmp_path / "a.jpg", exif=exif_with(focal_35mm=0))
    assert load_image(tmp_path / "a.jpg").focal_35mm is None


def test_rgba_and_gray_images_become_rgb(tmp_path):
    Image.new("RGBA", (8, 6), (10, 20, 30, 128)).save(tmp_path / "a.png")
    Image.new("L", (8, 6), 77).save(tmp_path / "b.png")
    assert load_image(tmp_path / "a.png").rgb.shape == (6, 8, 3)
    assert (load_image(tmp_path / "b.png").rgb == 77).all()


def test_heic_photo_is_read_with_its_rotation_and_focal_length(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    image = pillow_heif.from_pillow(corner_image())
    image.save(tmp_path / "a.heic", quality=95, exif=exif_with(orientation=6, focal_35mm=26).tobytes())
    loaded = load_image(tmp_path / "a.heic")
    assert loaded.rgb.shape == (40, 20, 3)
    assert loaded.focal_35mm == 26.0


def test_file_that_is_not_an_image_raises_unsupported_image_error(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"this is not a picture")
    with pytest.raises(UnsupportedImageError):
        load_image(tmp_path / "a.jpg")


def test_missing_file_raises_unsupported_image_error(tmp_path):
    with pytest.raises(UnsupportedImageError):
        load_image(tmp_path / "nothing.jpg")
