"""Vertically stack two images (resize widths to match)."""

from __future__ import annotations

from PIL import Image


def stack_v(top: Image.Image, bottom: Image.Image) -> Image.Image:
    a = top.convert("RGB")
    b = bottom.convert("RGB")
    w = max(a.width, b.width)
    aa = a.resize((w, max(1, int(round(a.height * w / a.width)))), Image.Resampling.LANCZOS)
    bb = b.resize((w, max(1, int(round(b.height * w / b.width)))), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w, aa.height + bb.height))
    out.paste(aa, (0, 0))
    out.paste(bb, (0, aa.height))
    return out
