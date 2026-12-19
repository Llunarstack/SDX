"""90th percentile luminance."""

from __future__ import annotations

from PIL import Image

from utils.generation.percentile_luma import percentile_luma


def p90_luma(image: Image.Image) -> float:
    return percentile_luma(image, 90)
