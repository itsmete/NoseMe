"""Find a file's type from its first bytes. The file name and the browser's content type are never used."""

PNG = b"\x89PNG\r\n\x1a\n"
HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1"}
# DECISION: a list, not "any other brand". AVIF, audio-only M4A and the like are not a video we can use.
MP4_BRANDS = {b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"M4V ",
              b"dash", b"3gp4", b"3gp5", b"3gp6"}  # fmt: skip


def sniff(head: bytes) -> str | None:
    """The MIME type the first bytes say, or None when it is none of the five we take (or no bytes)."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(PNG):
        return "image/png"
    if head[4:8] == b"ftyp":  # ISO media: 4 size bytes, "ftyp", then the 4-byte major brand
        brand = head[8:12]
        if brand in HEIC_BRANDS:
            return "image/heic"
        if brand == b"qt  ":
            return "video/quicktime"
        if brand in MP4_BRANDS:
            return "video/mp4"
    return None


def accepts(slot: str, mime: str | None) -> bool:
    """A photo slot takes only photo types, the `video` slot only video types."""
    return mime is not None and mime.startswith("video/") == (slot == "video")
