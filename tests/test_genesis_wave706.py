"""Genesis wave 706: scale_uniform."""

from __future__ import annotations

from PIL import Image
from utils.generation.scale_uniform import scale_uniform


def test_scale_uniform():
    img = Image.new("RGB", (10, 20), (0, 0, 0))
    out = scale_uniform(img, factor=2.0)
    assert out.size == (20, 40)
