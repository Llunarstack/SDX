"""Genesis wave 154: capability scan."""

from __future__ import annotations

from utils.world.capability_scan import scan_modules


def test_scan_modules():
    report = scan_modules()
    assert report["total"] > 50
    assert report["by_root"]["utils/generation"] > 10
    assert any(p.endswith("audio_dit.py") for p in report["paths"]["models"])
