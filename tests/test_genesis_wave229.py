"""Genesis wave 229: kv store."""

from __future__ import annotations

from pathlib import Path

from utils.world.kv_store import KvStore


def test_kv_store(tmp_path: Path):
    store = KvStore(tmp_path / "kv.json")
    store.set("seed", 7)
    store.set("name", "a")
    assert KvStore(tmp_path / "kv.json").get("seed") == 7
    store.delete("name")
    assert store.get("name") is None
