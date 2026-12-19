"""95th percentile luminance."""

from __future__ import annotations

from PIL import Image

from utils.generation.percentile_luma import percentile_luma


def p95_luma(image: Image.Image) -> float:
    return percentile_luma(image, 95)
