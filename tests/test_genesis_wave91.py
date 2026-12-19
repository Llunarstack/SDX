"""Genesis wave 91: compare panel."""

from __future__ import annotations

from PIL import Image
from utils.generation.compare_panel import compare_panel


def test_compare():
    a = Image.new("RGB", (20, 20), (0, 0, 0))
    b = Image.new("RGB", (20, 20), (255, 0, 0))
    panel = compare_panel(a, b)
    assert panel.size[0] > 40
