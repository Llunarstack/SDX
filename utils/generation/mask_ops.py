"""Mask algebra for Neural Layer Engine: union, intersect, expand, feather."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def as_mask(image: Image.Image, *, threshold: int = 127) -> Image.Image:
    return image.convert("L").point(lambda p: 255 if p >= threshold else 0)


def mask_union(*masks: Image.Image) -> Image.Image:
    if not masks:
        raise ValueError("need masks")
    acc = np.asarray(as_mask(masks[0]), dtype=np.uint8)
    for m in masks[1:]:
        if m.size != masks[0].size:
            m = m.resize(masks[0].size, Image.Resampling.NEAREST)
        acc = np.maximum(acc, np.asarray(as_mask(m), dtype=np.uint8))
    return Image.fromarray(acc, mode="L")


def mask_intersect(*masks: Image.Image) -> Image.Image:
    if not masks:
        raise ValueError("need masks")
    acc = np.asarray(as_mask(masks[0]), dtype=np.uint8)
    for m in masks[1:]:
        if m.size != masks[0].size:
            m = m.resize(masks[0].size, Image.Resampling.NEAREST)
        acc = np.minimum(acc, np.asarray(as_mask(m), dtype=np.uint8))
    return Image.fromarray(acc, mode="L")


def mask_invert(mask: Image.Image) -> Image.Image:
    arr = 255 - np.asarray(as_mask(mask), dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


def mask_expand(mask: Image.Image, pixels: int = 2) -> Image.Image:
    if pixels <= 0:
        return as_mask(mask)
    m = as_mask(mask)
    for _ in range(pixels):
        m = m.filter(ImageFilter.MaxFilter(3))
    return m


def mask_feather(mask: Image.Image, radius: float = 2.0) -> Image.Image:
    return as_mask(mask).filter(ImageFilter.GaussianBlur(radius=max(0.1, radius)))
