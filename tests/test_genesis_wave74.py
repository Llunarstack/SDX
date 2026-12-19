"""Genesis wave 74: path sandbox."""

from __future__ import annotations

from pathlib import Path

import pytest
from utils.world.path_sandbox import PathEscapeError, resolve_under, safe_join


def test_path_sandbox(tmp_path: Path):
    (tmp_path / "layers").mkdir()
    p = safe_join(tmp_path, "layers", "a.png")
    assert p.parent == (tmp_path / "layers").resolve()
    with pytest.raises(PathEscapeError):
        resolve_under(tmp_path, "../outside.txt")
