"""Fit image into a target aspect by pad or crop."""

from __future__ import annotations

from PIL import Image

from utils.generation.smart_crop import smart_crop


def fit_aspect(
    image: Image.Image,
    *,
    width: int,
    height: int,
    mode: str = "pad",
    color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    img = image.convert("RGB")
    if mode == "crop":
        return smart_crop(img, width=width, height=height)
    # pad / letterbox
    scale = min(width / img.size[0], height / img.size[1])
    nw, nh = max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), color)
    canvas.paste(resized, ((width - nw) // 2, (height - nh) // 2))
    return canvas
