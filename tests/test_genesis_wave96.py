"""Genesis wave 96: atomic write."""

from __future__ import annotations

from pathlib import Path

from utils.world.atomic_write import atomic_write_text


def test_atomic(tmp_path: Path):
    p = atomic_write_text(tmp_path / "a.txt", "hello")
    assert p.read_text(encoding="utf-8") == "hello"
