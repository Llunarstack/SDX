"""Genesis wave 213: UTC clock stamp."""

from __future__ import annotations

from utils.world.clock_stamp import parse_iso, utc_now_iso


def test_clock_stamp():
    ts = utc_now_iso()
    assert ts.endswith("Z")
    dt = parse_iso(ts)
    assert dt.tzinfo is not None
