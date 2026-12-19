"""Clear blend: zero alpha everywhere (transparent canvas of base size)."""

from __future__ import annotations

from PIL import Image


def clear_blend(base: Image.Image, overlay: Image.Image | None = None) -> Image.Image:
    del overlay  # API symmetry with other blends
    return Image.new("RGBA", base.size, (0, 0, 0, 0))
