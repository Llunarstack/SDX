"""Rough uncompressed RGB byte estimate."""

from __future__ import annotations

from PIL import Image

from utils.generation.pixel_count import pixel_count


def bytes_estimate(image: Image.Image, *, channels: int = 3) -> int:
    return pixel_count(image) * max(1, int(channels))
