"""Percentile contrast stretch: clip ``cutoff`` of each channel's tails, then stretch.

Alias companion to auto_contrast; auto_levels stretches min..max with no percentile cutoff.
"""

from __future__ import annotations

from PIL import Image

from utils.generation.auto_contrast import auto_contrast


def contrast_stretch(image: Image.Image, *, cutoff: float = 0.02) -> Image.Image:
    return auto_contrast(image, cutoff=cutoff)
