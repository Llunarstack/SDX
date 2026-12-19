"""Genesis wave 144: safe_resize."""

from __future__ import annotations

from PIL import Image
from utils.generation.safe_resize import safe_resize


def test_safe_resize_max_edge_no_upscale():
    img = Image.new("RGB", (50, 40), (1, 2, 3))
    out = safe_resize(img, max_edge=100)
    assert out.size == (50, 40)
    down = safe_resize(img, max_edge=25)
    assert max(down.size) == 25
    wide = safe_resize(img, width=100)
    assert wide.size[0] == 100 and wide.size[1] == 80
