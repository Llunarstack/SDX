"""True if two images share the same mode."""

from __future__ import annotations

from PIL import Image


def same_mode(a: Image.Image, b: Image.Image) -> bool:
    return a.mode == b.mode
