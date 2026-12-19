"""Resize every frame to a common size."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image


def resize_all(frames: Sequence[Image.Image], size: tuple[int, int]) -> list[Image.Image]:
    tw, th = int(size[0]), int(size[1])
    return [f.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR) for f in frames]
