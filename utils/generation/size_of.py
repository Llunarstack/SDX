"""Report image size as dict for manifests."""

from __future__ import annotations

from PIL import Image


def size_of(image: Image.Image) -> dict[str, int]:
    w, h = image.size
    return {"width": int(w), "height": int(h), "pixels": int(w * h)}
