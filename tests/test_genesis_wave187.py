"""Genesis wave 187: directory fingerprint."""

from __future__ import annotations

from pathlib import Path

from utils.world.fingerprint import dir_fingerprint, file_fingerprint


def test_fingerprint(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    assert file_fingerprint(p) == file_fingerprint(p)
    (tmp_path / "b.txt").write_text("world", encoding="utf-8")
    fp = dir_fingerprint(tmp_path, pattern="*.txt")
    assert len(fp) == 64
