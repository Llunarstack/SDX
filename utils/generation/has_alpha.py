"""True if image has an alpha channel."""

from __future__ import annotations

from PIL import Image


def has_alpha(image: Image.Image) -> bool:
    return image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info)
