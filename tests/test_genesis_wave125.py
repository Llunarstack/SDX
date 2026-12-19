"""Genesis wave 125: percent."""

from __future__ import annotations

from utils.generation.percent import percent


def test_percent():
    assert percent(0.5) == "50.0%"
    assert percent(1 / 3, digits=0) == "33%"
