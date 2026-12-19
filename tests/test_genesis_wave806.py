"""Genesis wave 806: load_rgb roundtrip via temp file."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.load_rgb import load_rgb


def test_wave806(tmp_path: Path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (4, 4), (10, 20, 30, 255)).save(p)
    out = load_rgb(p)
    assert out.mode == "RGB" and out.size == (4, 4)
