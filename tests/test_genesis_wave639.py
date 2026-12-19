"""Genesis wave 639: hdr_merge_proxy."""

from __future__ import annotations

from PIL import Image
from utils.generation.hdr_merge_proxy import hdr_merge_proxy


def test_hdr_merge_proxy():
    a = Image.new("RGB", (4, 4), (0, 0, 0))
    b = Image.new("RGB", (4, 4), (100, 100, 100))
    out = hdr_merge_proxy([a, b], weights=[1, 1])
    assert out.getpixel((0, 0)) == (50, 50, 50)
