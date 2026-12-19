"""Rotate image 90° counterclockwise (k times)."""

from __future__ import annotations

from PIL import Image


def rotate90(image: Image.Image, *, k: int = 1) -> Image.Image:
    img = image.convert("RGB")
    turns = int(k) % 4
    if turns == 0:
        return img.copy()
    return img.transpose(
        [
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        ][turns - 1]
    )
