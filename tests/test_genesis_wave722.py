"""Genesis wave 722: percent_clamp."""

from __future__ import annotations

from utils.world.percent_clamp import percent_clamp


def test_percent_clamp():
    assert percent_clamp(150) == 100.0
    assert percent_clamp(-5) == 0.0
