"""Genesis wave 131: ensure_dir."""

from __future__ import annotations

from pathlib import Path

from utils.world.ensure_dir import ensure_dir


def test_ensure_dir(tmp_path: Path):
    d = ensure_dir(tmp_path / "a" / "b")
    assert d.is_dir()
