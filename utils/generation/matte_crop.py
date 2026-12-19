"""Crop to non-transparent / non-fill bounding box (matte trim)."""

from __future__ import annotations

from PIL import Image


def matte_bbox(
    img: Image.Image,
    *,
    alpha_thresh: int = 8,
    fill: tuple[int, int, int] | None = None,
    fill_tol: int = 8,
) -> tuple[int, int, int, int] | None:
    """Return ``(left, top, right, bottom)`` exclusive bbox or ``None`` if empty."""
    if img.mode == "RGBA" and fill is None:
        alpha = img.split()[-1]
        return alpha.getbbox() if alpha.getextrema()[1] >= alpha_thresh else None
    rgb = img.convert("RGB")
    if fill is None:
        # treat near-black as empty matte
        fill = (0, 0, 0)
    w, h = rgb.size
    pix = rgb.load()
    left, top, right, bottom = w, h, 0, 0
    found = False
    for y in range(h):
        for x in range(w):
            r, g, b = pix[x, y]
            if (
                abs(r - fill[0]) > fill_tol
                or abs(g - fill[1]) > fill_tol
                or abs(b - fill[2]) > fill_tol
            ):
                found = True
                left = min(left, x)
                top = min(top, y)
                right = max(right, x + 1)
                bottom = max(bottom, y + 1)
    return (left, top, right, bottom) if found else None


def matte_crop(img: Image.Image, **kwargs: object) -> Image.Image:
    box = matte_bbox(img, **kwargs)  # type: ignore[arg-type]
    if box is None:
        return img.copy()
    return img.crop(box)
