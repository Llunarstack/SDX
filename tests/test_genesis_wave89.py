"""Genesis wave 89: png optimize."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.png_optimize import optimize_png


def test_optimize(tmp_path: Path):
    p = tmp_path / "a.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(p)
    out = optimize_png(p, out=tmp_path / "b.png")
    assert out.is_file()
