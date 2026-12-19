"""Plus lighter: clamp(base + overlay) — same as linear dodge / add."""

from __future__ import annotations

from PIL import Image

from utils.generation.linear_dodge import linear_dodge


def plus_lighter(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return linear_dodge(base, overlay)
