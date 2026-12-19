"""Paste overlay centered onto base."""

from __future__ import annotations

from PIL import Image


def paste_center(base: Image.Image, overlay: Image.Image) -> Image.Image:
    bg = base.convert("RGBA")
    ov = overlay.convert("RGBA")
    x = (bg.width - ov.width) // 2
    y = (bg.height - ov.height) // 2
    out = bg.copy()
    out.alpha_composite(ov, dest=(x, y))
    return out.convert("RGB")
