"""Genesis wave 426: log10."""

from __future__ import annotations

from utils.world.log10 import log10


def test_log10():
    assert abs(log10(1000) - 3.0) < 1e-9
