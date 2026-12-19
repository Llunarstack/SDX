"""Exact 90° rotations / flips for layer ops."""

from __future__ import annotations

from PIL import Image


def rotate90(image: Image.Image, *, k: int = 1) -> Image.Image:
    img = image.convert("RGB")
    k = k % 4
    for _ in range(k):
        img = img.transpose(Image.Transpose.ROTATE_90)
    return img


def flip_h(image: Image.Image) -> Image.Image:
    return image.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def flip_v(image: Image.Image) -> Image.Image:
    return image.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
