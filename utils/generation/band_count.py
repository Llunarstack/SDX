"""Number of bands/channels in an image."""

from __future__ import annotations

from PIL import Image


def band_count(image: Image.Image) -> int:
    return len(image.getbands())
