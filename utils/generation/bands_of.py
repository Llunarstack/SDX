"""Return band names tuple."""

from __future__ import annotations

from PIL import Image


def bands_of(image: Image.Image) -> tuple[str, ...]:
    return image.getbands()
