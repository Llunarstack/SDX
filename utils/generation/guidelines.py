"""Composition guideline overlays (rule-of-thirds / center / diagonals) for previews."""

from __future__ import annotations

from PIL import Image, ImageDraw


def draw_guidelines(
    img: Image.Image,
    *,
    mode: str = "thirds",
    color: tuple[int, int, int, int] = (255, 255, 0, 160),
    width: int = 1,
) -> Image.Image:
    """Return an RGBA copy of ``img`` with guideline strokes."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    if mode == "thirds":
        for x in (w / 3, 2 * w / 3):
            draw.line([(x, 0), (x, h)], fill=color, width=width)
        for y in (h / 3, 2 * h / 3):
            draw.line([(0, y), (w, y)], fill=color, width=width)
    elif mode == "center":
        draw.line([(w / 2, 0), (w / 2, h)], fill=color, width=width)
        draw.line([(0, h / 2), (w, h / 2)], fill=color, width=width)
    elif mode == "diagonals":
        draw.line([(0, 0), (w, h)], fill=color, width=width)
        draw.line([(w, 0), (0, h)], fill=color, width=width)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return Image.alpha_composite(base, overlay)
