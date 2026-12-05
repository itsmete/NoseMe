import pytest

from noseme_api.sniff import accepts, sniff

HEIC = (b"heic", b"heix", b"hevc", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1")


def ftyp(brand: bytes) -> bytes:  # ISO media header: size 24, "ftyp", major brand, minor version
    return b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00"


@pytest.mark.parametrize(
    ("head", "mime"),
    [
        (b"\xff\xd8\xff\xe0\x00\x10", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n\x00\x00", "image/png"),
        *[(ftyp(b), "image/heic") for b in HEIC],
        (ftyp(b"qt  "), "video/quicktime"),
        *[(ftyp(b), "video/mp4") for b in (b"isom", b"iso2", b"mp41", b"mp42", b"avc1", b"M4V ")],
    ],
)
def test_the_first_bytes_name_the_type(head, mime):
    assert sniff(head) == mime


@pytest.mark.parametrize(
    "head",
    [b"", b"\xff\xd8", b"GIF89a", b"%PDF-1.7", b"hello, not a photo", ftyp(b"avif"), b"\x00\x00\x00\x18ftyp"],
    ids=["empty", "short jpeg", "gif", "pdf", "text", "unknown brand", "no brand"],
)
def test_anything_else_has_no_type(head):
    assert sniff(head) is None


@pytest.mark.parametrize(
    ("slot", "mime", "taken"),
    [("front", "image/heic", True), ("left90", "image/png", True), ("front", "video/mp4", False),
     ("video", "video/quicktime", True), ("video", "image/jpeg", False), ("video", None, False)],
)  # fmt: skip
def test_a_photo_slot_takes_photos_and_the_video_slot_takes_videos(slot, mime, taken):
    assert accepts(slot, mime) is taken
