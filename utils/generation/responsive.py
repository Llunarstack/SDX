"""Responsive artwork v0: recompose for a new aspect ratio instead of naive crop when possible."""

from __future__ import annotations

from PIL import Image


def recompose_aspect(
    image: Image.Image,
    width: int,
    height: int,
    *,
    mode: str = "letterbox",
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Fit ``image`` into ``width``×``height``.

    ``letterbox``: preserve full content with bars.
    ``cover``: scale to cover then center-crop (standard).
    ``stretch``: ignore aspect.
    """
    img = image.convert("RGB")
    if mode == "stretch":
        return img.resize((width, height), Image.Resampling.LANCZOS)
    src_w, src_h = img.size
    if mode == "letterbox":
        scale = min(width / src_w, height / src_h)
        nw, nh = max(1, int(src_w * scale)), max(1, int(src_h * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (width, height), fill)
        canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
        return canvas
    if mode == "cover":
        scale = max(width / src_w, height / src_h)
        nw, nh = max(1, int(src_w * scale)), max(1, int(src_h * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - width) // 2
        top = (nh - height) // 2
        return resized.crop((left, top, left + width, top + height))
    raise ValueError(f"unknown mode {mode!r}")
