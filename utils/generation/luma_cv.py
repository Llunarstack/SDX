"""Coefficient of variation of luma (std/mean)."""

from __future__ import annotations

from PIL import Image

from utils.generation.mean_luma import mean_luma
from utils.generation.std_luma import std_luma


def luma_cv(image: Image.Image, eps: float = 1e-12) -> float:
    m = mean_luma(image)
    return std_luma(image) / max(abs(m), float(eps))
