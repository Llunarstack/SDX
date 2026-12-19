"""Genesis wave 183: poster grid."""

from __future__ import annotations

from PIL import Image
from utils.generation.poster_grid import poster_grid


def test_poster_grid():
    imgs = [Image.new("RGB", (32, 32), (i * 40, 0, 0)) for i in range(4)]
    out = poster_grid(imgs, cols=2, tile=16, labels=["a", "b", "c", "d"])
    assert out.size[0] > 16 and out.size[1] > 16
