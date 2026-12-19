"""Genesis wave 798: info_summary."""

from __future__ import annotations

from PIL import Image
from utils.generation.info_summary import info_summary


def test_wave798():
    s = info_summary(Image.new("RGB", (3, 4)))
    assert s["mode"] == "RGB" and s["size"] == (3, 4)
