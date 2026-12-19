"""Genesis wave 78: hash tree."""

from __future__ import annotations

from pathlib import Path

from utils.world.hash_tree import build_hash_tree, write_hash_tree


def test_hash_tree(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "b.txt").write_text("yo", encoding="utf-8")
    tree = build_hash_tree(tmp_path)
    assert "a.txt" in tree["files"] and tree["root"]
    out = write_hash_tree(tmp_path)
    assert out.is_file()
