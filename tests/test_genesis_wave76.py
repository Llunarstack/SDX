"""Genesis wave 76: flipbook GIF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.flipbook import write_gif


def test_gif(tmp_path: Path):
    frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(3)]
    out = write_gif(frames, tmp_path / "a.gif", duration_ms=50)
    assert out.is_file() and out.stat().st_size > 20
