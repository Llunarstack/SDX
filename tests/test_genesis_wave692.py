"""Genesis wave 692: fit_cover."""

from __future__ import annotations

from PIL import Image
from utils.generation.fit_cover import fit_cover


def test_fit_cover():
    img = Image.new("RGB", (100, 50), (1, 2, 3))
    out = fit_cover(img, (40, 40))
    assert out.size == (40, 40)
