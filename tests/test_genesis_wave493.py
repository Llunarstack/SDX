"""Genesis wave 493: sharpen_kernel."""

from __future__ import annotations

from PIL import Image
from utils.generation.sharpen_kernel import sharpen_kernel


def test_sharpen_kernel():
    img = Image.new("RGB", (16, 16), (100, 100, 100))
    out = sharpen_kernel(img, passes=1)
    assert out.size == img.size
