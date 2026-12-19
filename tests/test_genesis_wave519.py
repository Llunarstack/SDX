"""Genesis wave 519: tilt_shift."""

from __future__ import annotations

from PIL import Image
from utils.generation.tilt_shift import tilt_shift


def test_tilt_shift():
    img = Image.new("RGB", (32, 48), (80, 80, 80))
    out = tilt_shift(img, focus_y=0.5, band=0.25, blur_radius=2.0)
    assert out.size == img.size
