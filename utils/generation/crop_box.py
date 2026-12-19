"""Crop by explicit (left, top, right, bottom) box."""

from __future__ import annotations

from PIL import Image


def crop_box(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return image.convert("RGB").crop(box)
