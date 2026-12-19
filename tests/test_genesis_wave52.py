"""Genesis wave 52: idea index."""

from __future__ import annotations

from utils.world.idea_index import index_report, list_genesis_modules


def test_idea_index():
    mods = list_genesis_modules()
    assert any("export_psd" in m["path"] for m in mods)
    report = index_report()
    assert report["count"] == len(mods)
    assert len(mods) >= 20
