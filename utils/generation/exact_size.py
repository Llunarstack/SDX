"""True if image size equals target."""

from __future__ import annotations

from PIL import Image


def exact_size(image: Image.Image, size: tuple[int, int]) -> bool:
    return image.size == (int(size[0]), int(size[1]))
