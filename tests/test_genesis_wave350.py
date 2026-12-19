"""Genesis wave 350: mid."""

from __future__ import annotations

from utils.world.mid import mid


def test_mid():
    assert abs(mid(0, 10) - 5) < 1e-9
