"""Linear dodge: base + overlay (clamped) — alias of add_blend semantics."""

from __future__ import annotations

from PIL import Image

from utils.generation.add_blend import add_blend


def linear_dodge(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return add_blend(base, overlay)
