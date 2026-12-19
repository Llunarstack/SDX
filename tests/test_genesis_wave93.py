"""Genesis wave 93: progress burn-in."""

from __future__ import annotations

from PIL import Image
from utils.generation.progress_bar_burnin import burn_progress


def test_progress():
    img = Image.new("RGB", (64, 32), (10, 10, 10))
    out = burn_progress(img, 0.5)
    assert out.size == img.size
    assert out.getpixel((20, 28)) != (10, 10, 10)
