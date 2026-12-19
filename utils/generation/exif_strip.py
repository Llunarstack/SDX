"""Strip EXIF / metadata by round-tripping pixels through a clean Image."""

from __future__ import annotations

from io import BytesIO

from PIL import Image


def strip_exif(img: Image.Image) -> Image.Image:
    """Return a copy with no EXIF/info dict (pixel data preserved)."""
    buf = BytesIO()
    img.convert(img.mode).save(buf, format="PNG")
    buf.seek(0)
    clean = Image.open(buf)
    clean.load()
    return clean.copy()
