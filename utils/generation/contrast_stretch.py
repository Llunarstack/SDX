"""Percentile contrast stretch (alias companion to auto_levels)."""

from __future__ import annotations

from PIL import Image

from utils.generation.auto_levels import auto_levels


def contrast_stretch(image: Image.Image, *, low: float = 2.0, high: float = 98.0) -> Image.Image:
    return auto_levels(image, low_pct=low, high_pct=high)
