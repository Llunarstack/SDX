"""Genesis wave 24: histogram match, grid layout."""

from __future__ import annotations

from PIL import Image
from utils.generation.grid_layout import make_grid, render_label_grid
from utils.generation.histogram_match import match_histogram


def test_histogram_and_grid():
    src = Image.new("RGB", (32, 32), (50, 50, 50))
    ref = Image.new("RGB", (32, 32), (200, 100, 50))
    out = match_histogram(src, ref)
    assert out.size == src.size
    assert list(out.getpixel((16, 16))) != list(src.getpixel((16, 16)))

    cells = make_grid(100, 100, rows=2, cols=2)
    assert len(cells) == 4
    sheet = render_label_grid(["a", "b", "c"], width=120, height=80)
    assert sheet.size == (120, 80)
