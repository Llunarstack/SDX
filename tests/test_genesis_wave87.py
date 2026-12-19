"""Genesis wave 87: thumbnail."""

from __future__ import annotations

from PIL import Image
from utils.generation.thumbnail import make_thumbnail


def test_thumb():
    img = Image.new("RGB", (400, 200), (1, 2, 3))
    t = make_thumbnail(img, max_side=100)
    assert max(t.size) == 100
    small = Image.new("RGB", (40, 40), (1, 2, 3))
    assert make_thumbnail(small, max_side=100).size == (40, 40)
