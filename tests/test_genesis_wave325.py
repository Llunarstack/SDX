"""Genesis wave 325: step."""

from __future__ import annotations

from utils.world.step import step


def test_step():
    assert step(0.5, 0.4) == 0.0
    assert step(0.5, 0.5) == 1.0
