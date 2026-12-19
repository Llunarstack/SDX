"""Alias wrapper: entropy of luma histogram."""

from __future__ import annotations

from PIL import Image

from utils.generation.entropy_luma import entropy_luma


def luma_histogram_entropy(image: Image.Image) -> float:
    return entropy_luma(image)
