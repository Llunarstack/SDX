"""Resize image to match another image's size."""

from __future__ import annotations

from PIL import Image

from utils.generation.resize_exact import resize_exact


def match_size(image: Image.Image, reference: Image.Image) -> Image.Image:
    return resize_exact(image, reference.size)
