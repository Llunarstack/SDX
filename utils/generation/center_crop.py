"""Center crop to exact size."""

from __future__ import annotations

from PIL import Image


def center_crop(image: Image.Image, width: int, height: int) -> Image.Image:
    img = image.convert("RGB")
    w, h = img.size
    if w < width or h < height:
        # pad first
        canvas = Image.new("RGB", (max(w, width), max(h, height)), (0, 0, 0))
        canvas.paste(img, ((canvas.size[0] - w) // 2, (canvas.size[1] - h) // 2))
        img = canvas
        w, h = img.size
    x0 = (w - width) // 2
    y0 = (h - height) // 2
    return img.crop((x0, y0, x0 + width, y0 + height))
