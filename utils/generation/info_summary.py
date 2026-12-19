"""Tiny dict summary of an image."""

from __future__ import annotations

from PIL import Image


def info_summary(image: Image.Image) -> dict[str, object]:
    return {"mode": image.mode, "size": image.size, "format": image.format}
