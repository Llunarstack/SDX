"""Genesis wave 85: safe open."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from utils.generation.safe_open import safe_open_image
from utils.world.path_sandbox import PathEscapeError


def test_safe_open(tmp_path: Path):
    p = tmp_path / "x.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(p)
    img = safe_open_image(tmp_path, "x.png")
    assert img.size == (4, 4)
    (tmp_path / "x.exe").write_bytes(b"MZ")
    with pytest.raises(ValueError):
        safe_open_image(tmp_path, "x.exe")
    with pytest.raises(PathEscapeError):
        safe_open_image(tmp_path, "../x.png")
