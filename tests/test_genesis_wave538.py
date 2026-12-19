"""Genesis wave 538: focus_pull."""

from __future__ import annotations

from PIL import Image
from utils.generation.focus_pull import focus_pull


def test_focus_pull():
    img = Image.new("RGB", (16, 16), (100, 100, 100))
    out = focus_pull(img, t=0.5, radius=2.0)
    assert out.size == img.size
