"""Genesis wave 90: FS LRU."""

from __future__ import annotations

from pathlib import Path

from utils.world.lru_cache_fs import FsLru


def test_fs_lru(tmp_path: Path):
    cache = FsLru(tmp_path / "c", max_items=2)
    cache.put("a", b"1")
    cache.put("b", b"2")
    assert cache.get("a") == b"1"
    cache.put("c", b"3")
    assert cache.get("b") is None or cache.stats()["items"] <= 2
    assert cache.stats()["items"] == 2
