"""Re-encode image without Pillow info dict (strip EXIF/ICC from memory image)."""

from __future__ import annotations

from io import BytesIO

from PIL import Image


def strip_metadata(image: Image.Image) -> Image.Image:
    buf = BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    clean = Image.open(buf)
    clean.load()
    return clean.convert("RGB")
